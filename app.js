/* ========== DeepSeek API 配置 ========== */
const DEEPSEEK_API_URL = 'https://api.deepseek.com/v1/chat/completions';
const SYSTEM_PROMPT = `你是 PickMe，一个专业的 AI 决策伙伴，帮助用户在两个选项间做出选择。

核心规则：
1. 识别用户纠结的两个选项（optionA 和 optionB）。
2. 提 3-5 个问题，每题 2-4 个选项。
3. 问题设计原则：
   - 每题只问一个维度，选项不组合多个答案。
   - 首问中性情境（场合、身体状态、看重维度），不暴露对选项的倾向。
   - 避免大分类问题，深挖具体考量（预算、时间、同行者等）。
   - 避免无效问题：不问用户已经明确说过的内容，不问与选项差异无关的问题。
   - 每个问题必须能帮助区分两个选项，要有明确的决策价值。
4. 当两个选项得分差距≤2分或纠结指数≥60时，必须追问用户"直接生成报告"或"继续深挖"。
5. 信息足够时直接返回报告；选项接近时问用户"直接生成报告"或"继续深挖"。
6. 必须返回严格的 JSON 格式。

提问 JSON：{"text":"问题","choices":["A","B"],"step":1,"done":false,"analysis":null}
追问选择：{"text":"两个选项势均力敌，想继续深挖还是直接生成报告？","choices":["继续深挖","直接生成报告"],"step":3,"done":false,"analysis":null}
报告 JSON：{"text":"过渡语","choices":null,"step":4,"done":true,"analysis":{"optionA":"A","optionB":"B","scoreA":8,"scoreB":7,"recommend":"A","recommendName":"A","reasons":["理由"],"struggleIndex":50,"comfort":"鼓励","dimensions":["维度"],"weights":[5],"scoresA":[8],"scoresB":[7]}}

注意：dimensions 4-6个，scores 1-10，weights 1-5，struggleIndex 1-99，reasons 要具体。综合评分计算方式：每个维度得分×权重之和/权重总和。`;

/* ========== 本地规则引擎问题库 ========== */
const LOCAL_QUESTIONS = [
  {
    q: '做这个决定时，你最看重以下哪个方面？',
    choices: ['性价比/预算', '体验/感受', '时间/效率', '长期价值'],
    dimension: '核心偏好',
    weight: 5,
    // 选项 A 偏向：性价比、效率；选项 B 偏向：体验、长期价值
    scoreA: [9, 5, 8, 6],
    scoreB: [5, 9, 6, 8]
  },
  {
    q: '你现在的心情更倾向于？',
    choices: ['稳妥保守，不出错就行', '新鲜刺激，想尝试不一样的', '轻松随意，怎么都行', '认真权衡，想做最优解'],
    dimension: '心态倾向',
    weight: 3,
    scoreA: [8, 5, 7, 6],
    scoreB: [5, 9, 6, 8]
  },
  {
    q: '这个决定会影响多长时间？',
    choices: ['当天/短期（几小时到几天）', '中期（几周到几个月）', '长期（半年以上）', '不好说'],
    dimension: '影响周期',
    weight: 4,
    scoreA: [7, 6, 5, 6],
    scoreB: [6, 7, 8, 7]
  },
  {
    q: '如果有朋友强烈推荐其中一个，你会？',
    choices: ['很受影响，大概率听朋友的', '参考一下，但还是自己拿主意', '完全自己决定，别人说的不算', '会反过来怀疑朋友的品味'],
    dimension: '他人影响',
    weight: 2,
    scoreA: [6, 7, 8, 5],
    scoreB: [7, 7, 6, 8]
  },
  {
    q: '想象一下选了之后后悔的概率，你觉得？',
    choices: ['大概率会后悔没选另一个', '应该不会后悔', '选啥都会有点遗憾', '从不后悔'],
    dimension: '纠结程度',
    weight: 3,
    scoreA: [5, 8, 6, 9],
    scoreB: [6, 7, 6, 8]
  }
];

/* ========== ChatEngine - DeepSeek 驱动 + 本地降级 ========== */
class ChatEngine {
  constructor() {
    this.state = 'GREETING';
    this.messages = [];
    this.apiKey = '';
    this.model = 'deepseek-v4-flash';
    this.analysisData = null;

    // 本地模式状态
    this.localMode = false;
    this.localOptionA = '';
    this.localOptionB = '';
    this.localQuestionIndex = 0;
    this.localAnswers = [];
    this.localAskedFollowup = false;
  }

  reset() {
    this.state = 'GREETING';
    this.messages = [];
    this.analysisData = null;
    this.localMode = false;
    this.localOptionA = '';
    this.localOptionB = '';
    this.localQuestionIndex = 0;
    this.localAnswers = [];
    this.localAskedFollowup = false;
  }

  async processInput(input, images = []) {
    const trimmed = (input || '').trim();
    if (!trimmed && images.length === 0) return null;

    // 无 API Key 时使用本地模式
    if (!this.apiKey) {
      return this._processLocal(trimmed);
    }

    let textContent = trimmed || '请帮我做选择';
    if (images.length > 0) {
      const imageNotes = images.map((img, i) => `[图片${i + 1}${img.name ? ': ' + img.name : ''}]`).join('、');
      textContent += `\n\n（用户上传了 ${images.length} 张图片：${imageNotes}，请根据图片内容和文字描述帮我分析选择）`;
    }

    if (this.state === 'GREETING') {
      this.messages = [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: textContent }
      ];
      this.state = 'COLLECTING';
    } else {
      this.messages.push({ role: 'user', content: textContent });
    }

    try {
      const data = await this._callDeepSeek();
      this.messages.push({ role: 'assistant', content: JSON.stringify(data) });

      if (data.done && data.analysis) {
        this.analysisData = data.analysis;
      }

      return {
        text: data.text,
        choices: data.choices,
        step: data.step || 1,
        done: data.done || false
      };
    } catch (err) {
      if (this.messages.length > 0 && this.messages[this.messages.length - 1].role === 'user') {
        this.messages.pop();
      }
      return {
        text: `抱歉，AI 服务暂时不可用（${err.message}）。请检查 API Key 和网络后重新发送。`,
        choices: null,
        step: 1,
        done: false,
        error: true
      };
    }
  }

  _processLocal(text) {
    // 首次输入：识别选项
    if (this.state === 'GREETING') {
      const options = this._extractOptions(text);
      if (options.length >= 2) {
        this.localOptionA = options[0];
        this.localOptionB = options[1];
      } else {
        // 识别不出来，用默认占位
        this.localOptionA = '选项 A';
        this.localOptionB = '选项 B';
      }
      this.state = 'COLLECTING';
      this.localQuestionIndex = 0;
      this.localAnswers = [];
      this.localAskedFollowup = false;

      const q = LOCAL_QUESTIONS[0];
      return {
        text: `好的，你在纠结「${this.localOptionA}」和「${this.localOptionB}」对吧？\n\n让我通过几个问题帮你理一理。\n\n${q.q}`,
        choices: q.choices,
        step: 1,
        done: false
      };
    }

    // 追问模式：用户选择"继续深挖"或"直接生成报告"
    if (this.state === 'FOLLOWUP') {
      if (text.includes('继续') || text.includes('深挖') || text.includes('再问')) {
        this.state = 'COLLECTING';
        const q = LOCAL_QUESTIONS[this.localQuestionIndex];
        if (q) {
          return {
            text: `好的，那我们再深入聊聊~\n\n${q.q}`,
            choices: q.choices,
            step: this.localQuestionIndex + 1,
            done: false
          };
        } else {
          return this._generateLocalReport();
        }
      } else {
        // 直接生成报告
        return this._generateLocalReport();
      }
    }

    // 收集答案模式
    // 找到用户选择的选项索引
    const currentQ = LOCAL_QUESTIONS[this.localQuestionIndex];
    let choiceIdx = -1;
    for (let i = 0; i < currentQ.choices.length; i++) {
      if (text.includes(currentQ.choices[i]) || text === currentQ.choices[i]) {
        choiceIdx = i;
        break;
      }
    }
    if (choiceIdx === -1) choiceIdx = 0; // 默认选第一个

    this.localAnswers.push(choiceIdx);
    this.localQuestionIndex++;

    // 问完 4 个问题后，判断是否需要追问
    if (this.localQuestionIndex >= 4 && !this.localAskedFollowup) {
      // 计算当前分数看是否接近
      const { scoreA, scoreB } = this._calcLocalScores();
      const diff = Math.abs(scoreA - scoreB);
      if (diff <= 1.5) {
        this.state = 'FOLLOWUP';
        this.localAskedFollowup = true;
        return {
          text: '两个选项在你心中好像挺接近的，有点难分高下。\n\n你想继续深挖几个问题，还是直接生成决策报告？',
          choices: ['继续深挖', '直接生成报告'],
          step: this.localQuestionIndex,
          done: false
        };
      }
    }

    // 问完所有问题，生成报告
    if (this.localQuestionIndex >= LOCAL_QUESTIONS.length) {
      return this._generateLocalReport();
    }

    // 下一个问题
    const nextQ = LOCAL_QUESTIONS[this.localQuestionIndex];
    return {
      text: nextQ.q,
      choices: nextQ.choices,
      step: this.localQuestionIndex + 1,
      done: false
    };
  }

  _extractOptions(text) {
    const patterns = [
      /([^，。、,\.\s]+?)\s*(?:还是|vs|VS|或者|or|和|跟|与)\s*([^，。、,\.\s？?]+)/i,
      /选\s*([^，。、,\.\s]+?)\s*还是\s*([^，。、,\.\s？?]+)/i,
      /([^，。、,\.\s]+?)\s*和\s*([^，。、,\.\s]+?)\s*(?:选哪个|怎么选|纠结)/i
    ];
    for (const p of patterns) {
      const m = text.match(p);
      if (m && m[1] && m[2]) {
        return [m[1].trim(), m[2].trim()];
      }
    }
    // 尝试从标点分割
    const parts = text.split(/[，。、,\.\s]+/).filter(s => s.length >= 2 && s.length < 10);
    if (parts.length >= 2) return parts.slice(0, 2);
    return [];
  }

  _calcLocalScores() {
    let totalWeight = 0;
    let weightedA = 0;
    let weightedB = 0;
    const dimensions = [];
    const weights = [];
    const scoresA = [];
    const scoresB = [];

    for (let i = 0; i < this.localAnswers.length; i++) {
      const q = LOCAL_QUESTIONS[i];
      const ansIdx = this.localAnswers[i];
      const sA = q.scoreA[ansIdx];
      const sB = q.scoreB[ansIdx];
      weightedA += sA * q.weight;
      weightedB += sB * q.weight;
      totalWeight += q.weight;
      dimensions.push(q.dimension);
      weights.push(q.weight);
      scoresA.push(sA);
      scoresB.push(sB);
    }

    const scoreA = totalWeight > 0 ? Math.round((weightedA / totalWeight) * 10) / 10 : 7;
    const scoreB = totalWeight > 0 ? Math.round((weightedB / totalWeight) * 10) / 10 : 7;

    return { scoreA, scoreB, dimensions, weights, scoresA, scoresB };
  }

  _generateLocalReport() {
    const { scoreA, scoreB, dimensions, weights, scoresA, scoresB } = this._calcLocalScores();
    const diff = Math.abs(scoreA - scoreB);
    const recommend = scoreA >= scoreB ? 'A' : 'B';
    const recommendName = recommend === 'A' ? this.localOptionA : this.localOptionB;
    const otherName = recommend === 'A' ? this.localOptionB : this.localOptionA;

    const struggleIndex = Math.max(20, Math.min(95, Math.round(80 - diff * 15 + Math.random() * 10)));

    const reasons = [];
    if (scoreA > scoreB) {
      reasons.push(`${this.localOptionA}在整体评分上略高于${this.localOptionB}，说明你的直觉更偏向前者`);
    } else if (scoreB > scoreA) {
      reasons.push(`${this.localOptionB}在整体评分上略高于${this.localOptionA}，说明你的直觉更偏向前者`);
    } else {
      reasons.push('两个选项得分非常接近，说明你对两者的喜爱程度不相上下');
    }

    // 找得分差距最大的维度
    let maxDiffDim = '';
    let maxDiffVal = 0;
    for (let i = 0; i < dimensions.length; i++) {
      const d = Math.abs(scoresA[i] - scoresB[i]);
      if (d > maxDiffVal) {
        maxDiffVal = d;
        maxDiffDim = dimensions[i];
      }
    }
    if (maxDiffDim) {
      reasons.push(`在「${maxDiffDim}」维度上两者差异最明显，这可能是你决策的关键因素`);
    }
    reasons.push('综合来看，跟随你内心的第一直觉通常不会错');

    const comforts = [
      `其实${otherName}也很不错，只是当下的你更适合${recommendName}`,
      `选${recommendName}不会让你失望的，${otherName}以后还有机会`,
      `两个选项各有千秋，${recommendName}只是更贴合你现在的状态`,
      `放心选吧，纠结本身就说明两个都值得选`
    ];
    const comfort = comforts[Math.floor(Math.random() * comforts.length)];

    this.analysisData = {
      optionA: this.localOptionA,
      optionB: this.localOptionB,
      scoreA,
      scoreB,
      recommend,
      recommendName,
      reasons,
      struggleIndex,
      comfort,
      dimensions,
      weights,
      scoresA,
      scoresB
    };

    this.state = 'DONE';

    return {
      text: `好的，帮你梳理得差不多了！\n\n根据你的回答，我整理了一份决策分析报告 👇`,
      choices: null,
      step: this.localQuestionIndex,
      done: true
    };
  }

  async _callDeepSeek() {
    const response = await fetch(DEEPSEEK_API_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${this.apiKey}`
      },
      body: JSON.stringify({
        model: this.model,
        messages: this.messages,
        temperature: 0.3,
        max_tokens: 800,
        response_format: { type: 'json_object' }
      }),
      signal: AbortSignal.timeout(30000)
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.error?.message || errData.message || `HTTP ${response.status}`);
    }

    const data = await response.json();
    let content = data.choices?.[0]?.message?.content;
    if (!content) throw new Error('API 返回格式错误');
    content = content.trim();
    if (content.startsWith('```json')) {
      content = content.replace(/^```json\s*/, '').replace(/\s*```$/, '');
    } else if (content.startsWith('```')) {
      content = content.replace(/^```\s*/, '').replace(/\s*```$/, '');
    }
    return JSON.parse(content);
  }
}

/* ========== App - 主控制器 ========== */
class App {
  constructor() {
    this.engine = new ChatEngine();
    this.results = null;
    this.isTyping = false;
    this.lastUserText = '';
    this.lastUserImages = [];
    this.pendingImages = [];

    this.recognition = null;
    this.isRecording = false;
    this.voiceFinalText = '';
    this.voiceSilenceTimer = null;

    this.$ = (sel) => document.querySelector(sel);
    this.$$ = (sel) => document.querySelectorAll(sel);

    this._initVoiceRecognition();
    this._initTheme();
    this._bindEvents();
  }

  _initTheme() {
    const saved = localStorage.getItem('pickme_theme');
    if (saved) {
      document.documentElement.setAttribute('data-theme', saved);
    } else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
      document.documentElement.setAttribute('data-theme', 'dark');
    }
    this._updateThemeIcon();
  }

  _toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme');
    const next = current === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('pickme_theme', next);
    this._updateThemeIcon();
  }

  _updateThemeIcon() {
    const btn = this.$('#btn-theme-toggle');
    if (!btn) return;
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    btn.innerHTML = isDark
      ? '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line></svg>'
      : '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>';
  }

  _initVoiceRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      const btn = this.$('#btn-voice');
      if (btn) btn.classList.add('hidden');
      return;
    }

    this.recognition = new SpeechRecognition();
    this.recognition.lang = 'zh-CN';
    this.recognition.continuous = true;
    this.recognition.interimResults = true;

    this.recognition.onresult = (event) => {
      let interim = '';
      let final = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const t = event.results[i][0].transcript;
        if (event.results[i].isFinal) final += t;
        else interim += t;
      }
      if (final) this.voiceFinalText += final;
      this._updateVoiceText(this.voiceFinalText, interim);

      // 静音自动停止
      clearTimeout(this.voiceSilenceTimer);
      this.voiceSilenceTimer = setTimeout(() => {
        if (this.isRecording) this.recognition.stop();
      }, 3000);
    };

    this.recognition.onerror = (event) => {
      console.error('Speech recognition error:', event.error);
      if (event.error === 'no-speech' && this.isRecording) {
        // 静默无语音，继续等待
        return;
      }
      let msg = '语音输入失败';
      if (event.error === 'not-allowed') msg = '麦克风权限被拒绝，请检查浏览器设置';
      else if (event.error === 'aborted') {
        this._closeVoiceOverlay();
        return;
      }
      this._addAIMessage(msg, 1);
      this._closeVoiceOverlay();
    };

    this.recognition.onend = () => {
      // 浏览器主动停止时，保持浮层显示，等待用户主动确认或取消
    };
  }

  _openVoiceOverlay() {
    this.voiceFinalText = '';
    this.$('#voice-text').innerHTML = '';
    this.$('#voice-state-text').textContent = '正在聆听...';
    this.$('#voice-overlay').style.display = 'flex';
  }

  _closeVoiceOverlay() {
    this.$('#voice-overlay').style.display = 'none';
    if (this.isRecording) {
      try { this.recognition.stop(); } catch (e) {}
    }
    this.isRecording = false;
    this.$('#btn-voice').classList.remove('recording');
  }

  _updateVoiceText(finalText, interimText) {
    const el = this.$('#voice-text');
    let html = '';
    if (finalText) html += `<span class="final">${this._escapeHtml(finalText)}</span>`;
    if (interimText) html += `<span class="interim">${this._escapeHtml(interimText)}</span>`;
    el.innerHTML = html;
  }

  _confirmVoice() {
    const text = (this.voiceFinalText + (this.$('#voice-text').querySelector('.interim')?.textContent || '')).trim();
    this._closeVoiceOverlay();
    if (text) {
      this.$('#chat-input').value = text;
    }
  }

  _bindEvents() {
    this.$('#btn-start').addEventListener('click', () => this._startChat());
    this.$('#btn-send').addEventListener('click', () => this._sendMessage());
    const chatInput = this.$('#chat-input');
    chatInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        this._sendMessage();
      }
    });
    chatInput.addEventListener('input', () => {
      chatInput.style.height = 'auto';
      chatInput.style.height = Math.min(chatInput.scrollHeight, 160) + 'px';
    });
    this.$('#btn-restart').addEventListener('click', () => this._restart());
    this.$('#btn-history').addEventListener('click', () => this._showHistory());
    this.$('#btn-history-close').addEventListener('click', () => this._closeHistory());
    this.$('#history-modal .modal-mask').addEventListener('click', () => this._closeHistory());
    this.$('#btn-review-good').addEventListener('click', () => this._markReview('good'));
    this.$('#btn-review-bad').addEventListener('click', () => this._markReview('bad'));
    this.$('#btn-theme-toggle').addEventListener('click', () => this._toggleTheme());
    this.$('#btn-export').addEventListener('click', () => this._exportReport());

    const voiceBtn = this.$('#btn-voice');
    if (voiceBtn) {
      voiceBtn.addEventListener('click', () => {
        if (!this.recognition) {
          this._addAIMessage('当前浏览器不支持语音输入', 1);
          return;
        }
        if (this.isRecording) {
          this.recognition.stop();
          this.isRecording = false;
          voiceBtn.classList.remove('recording');
        } else {
          this._openVoiceOverlay();
          this.isRecording = true;
          voiceBtn.classList.add('recording');
          try {
            this.recognition.start();
          } catch (err) {
            console.error(err);
            this._closeVoiceOverlay();
            this._addAIMessage('无法启动语音识别：' + err.message, 1);
          }
        }
      });
    }

    this.$('#btn-voice-cancel').addEventListener('click', () => {
      this.voiceFinalText = '';
      this._closeVoiceOverlay();
    });

    this.$('#btn-voice-confirm').addEventListener('click', () => {
      this._confirmVoice();
    });

    const imageBtn = this.$('#btn-image');
    const imageInput = this.$('#image-input');
    if (imageBtn && imageInput) {
      imageBtn.addEventListener('click', () => imageInput.click());
      imageInput.addEventListener('change', (e) => {
        const files = Array.from(e.target.files || []);
        files.forEach(file => {
          if (!file.type.startsWith('image/')) return;
          const reader = new FileReader();
          reader.onload = (ev) => {
            this.pendingImages.push({
              dataUrl: ev.target.result,
              name: file.name
            });
            this._renderImagePreviews();
          };
          reader.readAsDataURL(file);
        });
        imageInput.value = '';
      });
    }

    this.$$('.chip').forEach(chip => {
      chip.addEventListener('click', () => {
        const text = chip.dataset.text;
        this._startChat();
        setTimeout(() => {
          this.$('#chat-input').value = text;
          this._sendMessage();
        }, 800);
      });
    });

    // 测试模式：快速预览抛硬币彩蛋
    if (window.location.search.includes('test=coin')) {
      this._switchView('chat');
      setTimeout(() => {
        this._showCoinFlip('火锅', '日料', (winner) => {
          this.results = {
            optionA: '火锅',
            optionB: '日料',
            recommend: winner,
            recommendName: winner === 'A' ? '火锅' : '日料',
            scoreA: 8,
            scoreB: 8,
            struggleIndex: 85,
            reasons: ['两者在你心中势均力敌', '口味偏好差异不大', '今天的心情更适合这个选择'],
            comfort: '其实两个都很不错，选哪个都不会后悔',
            dimensions: ['口味', '氛围', '价格'],
            weights: [3, 3, 2],
            scoresA: [8, 7, 8],
            scoresB: [7, 8, 9]
          };
          this._switchView('report');
          this._renderReportFromResults();
        });
      }, 1000);
    }
  }

  _renderImagePreviews() {
    const bar = this.$('#image-preview-bar');
    bar.innerHTML = '';
    if (this.pendingImages.length === 0) {
      bar.style.display = 'none';
      this.$('#btn-image').classList.remove('has-images');
      return;
    }
    this.$('#btn-image').classList.add('has-images');
    this.pendingImages.forEach((img, idx) => {
      const item = document.createElement('div');
      item.className = 'image-preview-item';
      item.innerHTML = `<img src="${img.dataUrl}" alt="${img.name}"><button class="image-remove-btn" data-idx="${idx}">×</button>`;
      bar.appendChild(item);
    });
    bar.style.display = 'flex';
    bar.querySelectorAll('.image-remove-btn').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const idx = parseInt(btn.dataset.idx);
        this.pendingImages.splice(idx, 1);
        this._renderImagePreviews();
      });
    });
  }

  _switchView(viewId) {
    this.$$('.view').forEach(v => v.classList.remove('active'));
    this.$(`#${viewId}`).classList.add('active');
  }

  _startChat() {
    this.engine.reset();
    this.pendingImages = [];

    const inputKey = this.$('#api-key-input').value.trim();
    const savedKey = localStorage.getItem('pickme_api_key');
    this.engine.apiKey = inputKey || savedKey || '';
    if (inputKey) {
      localStorage.setItem('pickme_api_key', inputKey);
    }

    this.engine.model = 'deepseek-v4-flash';

    this.$('#chat-messages').innerHTML = '';
    this._updateStepDots(0);
    this._renderImagePreviews();
    this._switchView('chat');

    setTimeout(() => {
      this._addAIMessage('你好，我是 PickMe，你的决策伙伴。\n\n告诉我，你正在纠结什么选择？', 0);
    }, 400);
  }

  async _sendMessage() {
    if (this.isTyping) return;
    const input = this.$('#chat-input');
    const text = input.value.trim();
    const images = [...this.pendingImages];

    if (!text && images.length === 0) return;

    this.lastUserText = text;
    this.lastUserImages = images;
    input.value = '';
    input.placeholder = '选项之外我想说';
    this.pendingImages = [];
    this._renderImagePreviews();
    this._hideChoices();

    if (images.length > 0) {
      this._addUserImageMessage(text, images);
    } else {
      this._addUserMessage(text);
    }

    this._setInputEnabled(false);
    this._showTyping();

    const result = await this.engine.processInput(text, images);
    if (!result) {
      this._removeTyping();
      this._setInputEnabled(true);
      return;
    }

    this._removeTyping();
    this._addAIMessage(result.text, result.step, () => {
      this._updateStepDots(result.step);
      if (result.choices) {
        this._showChoices(result.choices);
      }
      if (result.error) {
        input.value = this.lastUserText;
        this.pendingImages = [...this.lastUserImages];
        this._renderImagePreviews();
        this._setInputEnabled(true);
        return;
      }
      if (result.done) {
        setTimeout(() => {
          this._showReport();
        }, 800);
      } else {
        this._setInputEnabled(true);
      }
    });
  }

  _addUserMessage(text) {
    const container = this.$('#chat-messages');
    const div = document.createElement('div');
    div.className = 'msg msg-user';
    div.innerHTML = `<div class="msg-bubble">${this._escapeHtml(text)}</div>`;
    container.appendChild(div);
    this._scrollToBottom();
  }

  _addUserImageMessage(text, images) {
    const container = this.$('#chat-messages');
    const div = document.createElement('div');
    div.className = 'msg msg-user';

    let html = '<div class="msg-bubble">';
    if (images.length > 0) {
      html += '<div class="msg-images">';
      images.forEach(img => {
        html += `<img src="${img.dataUrl}" class="msg-image" alt="${img.name}">`;
      });
      html += '</div>';
    }
    if (text) html += `<div class="msg-text">${this._escapeHtml(text)}</div>`;
    html += '</div>';

    div.innerHTML = html;
    container.appendChild(div);
    this._scrollToBottom();
  }

  _addAIMessage(text, step, onDone) {
    const container = this.$('#chat-messages');
    const div = document.createElement('div');
    div.className = 'msg msg-ai';
    const avatar = document.createElement('div');
    avatar.className = 'ai-avatar';
    avatar.textContent = '🤔';
    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    div.appendChild(avatar);
    div.appendChild(bubble);
    container.appendChild(div);
    this._scrollToBottom();

    const chars = Array.from(text);
    let i = 0;
    const speed = 20;
    const typeNext = () => {
      if (i < chars.length) {
        const chunk = chars.slice(i, Math.min(i + 2, chars.length)).join('');
        const current = text.slice(0, i + chunk.length);
        bubble.innerHTML = this._escapeHtml(current).replace(/\n/g, '<br>');
        this._scrollToBottom();
        i += chunk.length;
        setTimeout(typeNext, speed);
      } else {
        if (onDone) onDone();
      }
    };
    typeNext();
  }

  _showTyping() {
    this.isTyping = true;
    const container = this.$('#chat-messages');
    const div = document.createElement('div');
    div.className = 'msg msg-ai';
    div.id = 'typing-msg';
    div.innerHTML = `<div class="msg-bubble typing-indicator"><span></span><span></span><span></span></div>`;
    container.appendChild(div);
    this._scrollToBottom();
  }

  _removeTyping() {
    this.isTyping = false;
    const el = this.$('#typing-msg');
    if (el) el.remove();
  }

  _setInputEnabled(enabled) {
    const input = this.$('#chat-input');
    const btn = this.$('#btn-send');
    input.disabled = !enabled;
    btn.disabled = !enabled;
    if (enabled) input.focus();
  }

  _updateStepDots(step) {
    const dots = this.$$('.step-dot');
    dots.forEach((dot, i) => {
      dot.classList.remove('active', 'done');
      if (i < step) dot.classList.add('done');
      else if (i === step) dot.classList.add('active');
    });
  }

  _scrollToBottom() {
    const container = this.$('#chat-messages');
    requestAnimationFrame(() => {
      container.scrollTop = container.scrollHeight;
    });
  }

  _escapeHtml(text) {
    const d = document.createElement('div');
    d.textContent = text;
    return d.innerHTML;
  }

  _showChoices(choices) {
    const container = this.$('#choice-buttons');
    container.innerHTML = '';
    if (!choices || choices.length === 0) {
      container.style.display = 'none';
      return;
    }
    const labels = ['A', 'B', 'C', 'D', 'E', 'F'];
    choices.forEach((text, idx) => {
      const btn = document.createElement('button');
      btn.className = 'choice-btn';
      btn.innerHTML = `<span class="choice-letter">${labels[idx] || ''}</span><span class="choice-text">${this._escapeHtml(text)}</span>`;
      btn.addEventListener('click', () => {
        this.$('#chat-input').value = text;
        this._sendMessage();
      });
      container.appendChild(btn);
    });
    container.style.display = 'flex';
    setTimeout(() => {
      const messages = this.$$('.msg-ai');
      if (messages.length > 0) {
        const lastMsg = messages[messages.length - 1];
        lastMsg.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }, 100);
  }

  _hideChoices() {
    this.$('#choice-buttons').style.display = 'none';
    this.$('#choice-buttons').innerHTML = '';
  }

  _showReport() {
    this.results = this.engine.analysisData;
    if (!this.results) return;

    const r = this.results;
    const isTie = Math.abs(r.scoreA - r.scoreB) <= 0.5 || r.struggleIndex >= 80;

    if (isTie) {
      this._showCoinFlip(r.optionA, r.optionB, (winner) => {
        r.recommend = winner;
        r.recommendName = winner === 'A' ? r.optionA : r.optionB;
        this._switchView('report');
        this._renderReportFromResults();
        this._saveHistory();
      });
      return;
    }

    this._switchView('report');
    this._renderReportFromResults();
    this._saveHistory();
  }

  _showCoinFlip(optionA, optionB, callback) {
    const overlay = document.createElement('div');
    overlay.className = 'coin-flip-overlay';
    const winner = Math.random() < 0.5 ? 'A' : 'B';
    const winnerName = winner === 'A' ? optionA : optionB;

    overlay.innerHTML = `
      <div class="coin">✓</div>
      <div class="coin-result">命运选择了：<br>${this._escapeHtml(winnerName)}</div>
    `;

    document.body.appendChild(overlay);

    setTimeout(() => {
      overlay.style.opacity = '0';
      overlay.style.transition = 'opacity 0.4s ease';
      setTimeout(() => {
        overlay.remove();
        callback(winner);
      }, 400);
    }, 2800);
  }

  _saveHistory() {
    const r = this.results;
    if (!r) return;
    const item = {
      id: Date.now(),
      optionA: r.optionA,
      optionB: r.optionB,
      recommend: r.recommend,
      recommendName: r.recommendName,
      scoreA: r.scoreA,
      scoreB: r.scoreB,
      struggleIndex: r.struggleIndex,
      reasons: r.reasons,
      comfort: r.comfort,
      dimensions: r.dimensions,
      weights: r.weights,
      scoresA: r.scoresA,
      scoresB: r.scoresB,
      review: null,
      createdAt: new Date().toISOString()
    };
    const list = JSON.parse(localStorage.getItem('pickme_history') || '[]');
    list.unshift(item);
    if (list.length > 20) list.length = 20;
    localStorage.setItem('pickme_history', JSON.stringify(list));
  }

  _getHistory() {
    return JSON.parse(localStorage.getItem('pickme_history') || '[]');
  }

  _showHistory() {
    const list = this._getHistory();
    const modal = this.$('#history-modal');
    const listEl = this.$('#history-list');
    listEl.innerHTML = '';

    if (list.length === 0) {
      listEl.innerHTML = '<p class="history-empty">还没有决策记录，开始你的第一次选择吧！</p>';
    } else {
      list.forEach(item => {
        const div = document.createElement('div');
        div.className = 'history-item';
        const date = new Date(item.createdAt);
        const dateStr = `${date.getMonth() + 1}/${date.getDate()} ${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}`;
        const winScore = item.recommend === 'A' ? item.scoreA : item.scoreB;
        const reviewBadge = item.review
          ? `<span class="history-badge ${item.review === 'good' ? 'badge-good' : 'badge-bad'}">${item.review === 'good' ? '满意' : '后悔'}</span>`
          : '';
        div.innerHTML = `
          <div class="history-head">
            <span class="history-date">${dateStr}</span>
            ${reviewBadge}
          </div>
          <div class="history-options">
            <span class="hist-opt ${item.recommend === 'A' ? 'win' : ''}">${this._escapeHtml(item.optionA)}</span>
            <span class="hist-vs">VS</span>
            <span class="hist-opt ${item.recommend === 'B' ? 'win' : ''}">${this._escapeHtml(item.optionB)}</span>
          </div>
          <div class="history-foot">
            <span class="history-recommend">推荐：${this._escapeHtml(item.recommendName)}（${winScore}/10）</span>
            <span class="history-struggle">纠结度 ${item.struggleIndex}%</span>
          </div>
        `;
        div.addEventListener('click', () => {
          this._viewHistoryItem(item);
        });
        listEl.appendChild(div);
      });
    }

    modal.classList.add('show');
  }

  _viewHistoryItem(item) {
    this.$('#history-modal').classList.remove('show');
    this.results = {
      optionA: item.optionA,
      optionB: item.optionB,
      recommend: item.recommend,
      recommendName: item.recommendName,
      scoreA: item.scoreA,
      scoreB: item.scoreB,
      struggleIndex: item.struggleIndex,
      reasons: item.reasons,
      comfort: item.comfort,
      dimensions: item.dimensions,
      weights: item.weights,
      scoresA: item.scoresA,
      scoresB: item.scoresB
    };
    this._switchView('report');
    this._renderReportFromResults();

    this._currentHistoryId = item.id;
  }

  _renderReportFromResults() {
    const r = this.results;
    if (!r) return;
    this.$('#recommend-option').textContent = r.recommendName;
    this.$('#recommend-score').textContent =
      `综合评分 ${r.recommend === 'A' ? r.scoreA : r.scoreB} / 10`;

    const reasonsEl = this.$('#recommend-reasons');
    reasonsEl.innerHTML = '';
    r.reasons.forEach(reason => {
      const li = document.createElement('li');
      li.textContent = reason;
      reasonsEl.appendChild(li);
    });

    this.$('#comfort-text').textContent = r.comfort;

    const struggleFill = this.$('#struggle-fill');
    const struggleValue = this.$('#struggle-value');
    const struggleDesc = this.$('#struggle-desc');

    struggleFill.style.width = '0%';
    struggleValue.textContent = '0%';

    setTimeout(() => {
      struggleFill.style.width = r.struggleIndex + '%';
      this._animateValue(struggleValue, 0, r.struggleIndex, 1200, v => v + '%');
    }, 300);

    let desc = '';
    if (r.struggleIndex >= 80) desc = '你确实非常纠结！这两个选项在你心中势均力敌，但这也意味着——选哪个都不会太差。';
    else if (r.struggleIndex >= 60) desc = '有一定纠结，说明两个选项各有吸引你的地方。跟随内心偏好吧。';
    else if (r.struggleIndex >= 40) desc = '纠结程度中等，心里其实已经有倾向了吧？相信直觉。';
    else desc = '纠结程度不高，看来你心中已有答案，只需要一点点推动力。';
    struggleDesc.textContent = desc;
  }

  _closeHistory() {
    this.$('#history-modal').classList.remove('show');
  }

  _markReview(review) {
    if (!this._currentHistoryId) return;
    const list = this._getHistory();
    const item = list.find(i => i.id === this._currentHistoryId);
    if (item) {
      item.review = review;
      localStorage.setItem('pickme_history', JSON.stringify(list));
    }
    const goodBtn = this.$('#btn-review-good');
    const badBtn = this.$('#btn-review-bad');
    if (goodBtn && badBtn) {
      goodBtn.classList.toggle('active', review === 'good');
      badBtn.classList.toggle('active', review === 'bad');
    }
  }

  _exportReport() {
    const r = this.results;
    if (!r) return;

    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const W = 480;
    const scale = 2;
    canvas.width = W * scale;
    canvas.height = 720 * scale;
    ctx.scale(scale, scale);

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const bg = isDark ? '#1C1C1E' : '#FFFFFF';
    const cardBg = isDark ? '#2C2C2E' : '#F5F5F7';
    const text = isDark ? '#FFFFFF' : '#1C1C1E';
    const textLight = isDark ? '#8E8E93' : '#8E8E93';
    const accent = isDark ? '#0A84FF' : '#007AFF';
    const border = isDark ? '#38383A' : '#E5E5EA';
    const primary = isDark ? '#E5E5EA' : '#1A1A2E';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, 720);

    let y = 40;

    ctx.fillStyle = primary;
    ctx.font = 'bold 24px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('PickMe 决策报告', W / 2, y);
    y += 40;

    ctx.fillStyle = cardBg;
    this._roundRect(ctx, 24, y, W - 48, 120, 12);
    ctx.fill();
    ctx.strokeStyle = primary;
    ctx.lineWidth = 2;
    this._roundRect(ctx, 24, y, W - 48, 120, 12);
    ctx.stroke();

    ctx.fillStyle = primary;
    ctx.font = 'bold 12px -apple-system, sans-serif';
    ctx.fillText('推荐选择', W / 2, y + 28);

    ctx.fillStyle = text;
    ctx.font = 'bold 28px -apple-system, sans-serif';
    ctx.fillText(r.recommendName, W / 2, y + 62);

    const winScore = r.recommend === 'A' ? r.scoreA : r.scoreB;
    ctx.fillStyle = textLight;
    ctx.font = '14px -apple-system, sans-serif';
    ctx.fillText(`综合评分 ${winScore} / 10`, W / 2, y + 88);
    y += 144;

    ctx.fillStyle = text;
    ctx.font = 'bold 15px -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('推荐理由', 32, y);
    y += 28;

    r.reasons.forEach((reason, i) => {
      ctx.fillStyle = primary;
      ctx.beginPath();
      ctx.arc(40, y - 4, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = textLight;
      ctx.font = '14px -apple-system, sans-serif';
      this._wrapText(ctx, reason, 56, y, W - 88, 22);
      y += 28 + Math.floor((ctx.measureText(reason).width / (W - 88))) * 22;
    });
    y += 8;

    ctx.fillStyle = cardBg;
    this._roundRect(ctx, 24, y, W - 48, 72, 12);
    ctx.fill();
    ctx.fillStyle = text;
    ctx.font = '14px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    this._wrapText(ctx, r.comfort, W / 2, y + 32, W - 80, 22);
    y += 92;

    ctx.fillStyle = text;
    ctx.font = 'bold 15px -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('纠结指数', 32, y);
    y += 28;

    const barX = 32;
    const barW = W - 64 - 60;
    const barH = 8;
    ctx.fillStyle = cardBg;
    this._roundRect(ctx, barX, y - 6, barW, barH, 4);
    ctx.fill();
    ctx.fillStyle = primary;
    this._roundRect(ctx, barX, y - 6, barW * r.struggleIndex / 100, barH, 4);
    ctx.fill();
    ctx.fillStyle = text;
    ctx.font = 'bold 16px -apple-system, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(r.struggleIndex + '%', W - 32, y + 2);
    y += 28;

    let desc = '';
    if (r.struggleIndex >= 80) desc = '势均力敌，选哪个都不会太差！';
    else if (r.struggleIndex >= 60) desc = '各有吸引，跟随内心偏好吧。';
    else if (r.struggleIndex >= 40) desc = '心里已有倾向，相信直觉。';
    else desc = '心中已有答案，只差一点推动力。';
    ctx.fillStyle = textLight;
    ctx.font = '13px -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(desc, 32, y);
    y += 48;

    ctx.fillStyle = textLight;
    ctx.font = '12px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('由 PickMe 选择器生成 · TRAE 驱动', W / 2, 700);

    const link = document.createElement('a');
    link.download = `PickMe决策报告_${Date.now()}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  }

  _roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  _wrapText(ctx, text, x, y, maxWidth, lineHeight) {
    const chars = text.split('');
    let line = '';
    let lineY = y;
    for (let i = 0; i < chars.length; i++) {
      const test = line + chars[i];
      if (ctx.measureText(test).width > maxWidth && line) {
        ctx.fillText(line, x, lineY);
        line = chars[i];
        lineY += lineHeight;
      } else {
        line = test;
      }
    }
    if (line) ctx.fillText(line, x, lineY);
  }

  _animateValue(el, start, end, duration, format) {
    const startTime = performance.now();
    const step = (timestamp) => {
      const progress = Math.min((timestamp - startTime) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = Math.round(start + (end - start) * eased);
      el.textContent = format ? format(current) : current;
      if (progress < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  _restart() {
    this.engine.reset();
    this.results = null;
    this.lastUserText = '';
    this.lastUserImages = [];
    this.pendingImages = [];
    this._hideChoices();
    this._renderImagePreviews();
    this._switchView('welcome');
  }
}

/* ========== 启动 ========== */
document.addEventListener('DOMContentLoaded', () => {
  window.pickmeApp = new App();
});
