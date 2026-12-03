(() => {
  const LANGUAGE_STORAGE_KEY = "nyayasahay_language";
  const SESSION_STORAGE_KEY = "nyayasahay_session_id";
  const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"];
  const SUGGESTED_QUESTIONS = [
    "What are consumer rights regarding misleading advertisements?",
    "What constitutes an unfair trade practice under Consumer Protection Act?",
    "Who can file a consumer complaint and where?",
    "What are the remedies available for defective goods or services?"
  ];

  // DOM Elements
  const sidebar = document.getElementById("sidebar");
  const openSidebarBtn = document.getElementById("openSidebarBtn");
  const closeSidebarBtn = document.getElementById("closeSidebarBtn");
  const topKSlider = document.getElementById("topKSlider");
  const topKValue = document.getElementById("topKValue");
  const actsList = document.getElementById("actsList");
  const sessionDocsSection = document.getElementById("sessionDocsSection");
  const sessionDocsList = document.getElementById("sessionDocsList");
  const downloadBtn = document.getElementById("downloadBtn");
  const clearBtn = document.getElementById("clearBtn");
  const statusPill = document.getElementById("statusPill");

  const chatMessages = document.getElementById("chatMessages");
  const errorBanner = document.getElementById("errorBanner");
  const errorText = document.getElementById("errorText");
  const dismissErrorBtn = document.getElementById("dismissErrorBtn");

  const fileChipsContainer = document.getElementById("fileChipsContainer");
  const composerBar = document.getElementById("composerBar");
  const fileInput = document.getElementById("fileInput");
  const attachBtn = document.getElementById("attachBtn");
  const queryInput = document.getElementById("queryInput");
  const languageSelect = document.getElementById("languageSelect");
  const micBtn = document.getElementById("micBtn");
  const micIcon = micBtn.querySelector(".mic-icon");
  const micSpinner = micBtn.querySelector(".mic-spinner");
  const sendBtn = document.getElementById("sendBtn");
  const sendArrow = sendBtn.querySelector(".send-arrow");
  const sendSpinner = sendBtn.querySelector(".send-spinner");

  // State
  let sessionId = sessionStorage.getItem(SESSION_STORAGE_KEY);
  if (!sessionId) {
    sessionId = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
    sessionStorage.setItem(SESSION_STORAGE_KEY, sessionId);
  }

  let indexedActs = [];
  let stagedFiles = [];
  let messages = [];
  let isGenerating = false;
  let isRecording = false;
  let isTranscribing = false;
  let mediaRecorder = null;
  let mediaStream = null;
  let audioChunks = [];

  // Helpers
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function getFileIcon(filename) {
    const lower = filename.toLowerCase();
    if (lower.endsWith(".png") || lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "🖼️";
    if (lower.endsWith(".pdf")) return "📕";
    if (lower.endsWith(".docx")) return "📘";
    return "📄";
  }

  function showError(msg) {
    errorText.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.classList.add("hidden");
    errorText.textContent = "";
  }

  function setStatus(text, busy = false) {
    statusPill.textContent = text;
    statusPill.classList.toggle("busy", busy);
  }

  function autoResizeInput() {
    queryInput.style.height = "auto";
    queryInput.style.height = `${Math.min(queryInput.scrollHeight, 160)}px`;
  }

  function updateSendButtonState() {
    const hasText = queryInput.value.trim().length > 0;
    const hasFiles = stagedFiles.length > 0;
    sendBtn.disabled = isGenerating || isTranscribing || (!hasText && !hasFiles);
  }

  function renderMarkdown(rawText) {
    const escaped = escapeHtml(rawText || "");
    const lines = escaped.split(/\r?\n/);
    let html = "";
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        html += "</ul>";
        inUl = false;
      }
      if (inOl) {
        html += "</ol>";
        inOl = false;
      }
    };

    const formatInline = (text) => {
      return text
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>")
        .replace(/\[(Act|Uploaded|Uploaded Image):([^\]]+)\]/g, '<span class="citation-tag">[$1:$2]</span>');
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeLists();
        continue;
      }

      const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
      if (headingMatch) {
        closeLists();
        const level = Math.min(4, Math.max(3, headingMatch[1].length));
        html += `<h${level}>${formatInline(headingMatch[2])}</h${level}>`;
        continue;
      }

      const ulMatch = trimmed.match(/^[-*]\s+(.*)$/);
      if (ulMatch) {
        if (inOl) {
          html += "</ol>";
          inOl = false;
        }
        if (!inUl) {
          html += "<ul>";
          inUl = true;
        }
        html += `<li>${formatInline(ulMatch[1])}</li>`;
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (inUl) {
          html += "</ul>";
          inUl = false;
        }
        if (!inOl) {
          html += "<ol>";
          inOl = true;
        }
        html += `<li>${formatInline(olMatch[1])}</li>`;
        continue;
      }

      closeLists();
      html += `<p>${formatInline(trimmed)}</p>`;
    }

    closeLists();
    return html || `<p>${formatInline(escaped)}</p>`;
  }

  // Render File Chips
  function renderFileChips() {
    if (stagedFiles.length === 0) {
      fileChipsContainer.classList.add("hidden");
      fileChipsContainer.innerHTML = "";
      updateSendButtonState();
      return;
    }

    fileChipsContainer.classList.remove("hidden");
    fileChipsContainer.innerHTML = "";

    stagedFiles.forEach((file, index) => {
      const chip = document.createElement("div");
      chip.className = "file-chip";
      chip.innerHTML = `
        <span>${getFileIcon(file.name)}</span>
        <span>${escapeHtml(file.name)}</span>
        <span class="file-chip-size">${formatBytes(file.size)}</span>
        <button class="file-chip-remove" type="button" title="Remove file" aria-label="Remove ${escapeHtml(file.name)}">✕</button>
      `;
      chip.querySelector(".file-chip-remove").addEventListener("click", () => {
        stagedFiles.splice(index, 1);
        renderFileChips();
      });
      fileChipsContainer.appendChild(chip);
    });

    updateSendButtonState();
  }

  function addFilesToStage(fileList) {
    clearError();
    const invalid = [];
    for (const file of fileList) {
      const dotIdx = file.name.lastIndexOf(".");
      const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
      if (!ALLOWED_EXTENSIONS.includes(ext)) {
        invalid.push(file.name);
        continue;
      }
      const exists = stagedFiles.some(
        (existing) => existing.name === file.name && existing.size === file.size
      );
      if (!exists) {
        stagedFiles.push(file);
      }
    }

    if (invalid.length > 0) {
      showError(
        `Unsupported file(s): ${invalid.join(", ")}. Allowed types: .pdf, .docx, .txt, .png, .jpg.`
      );
    }
    renderFileChips();
  }

  // Render Chat Messages
  function renderMessages() {
    chatMessages.innerHTML = "";

    messages.forEach((msg) => {
      const row = document.createElement("div");
      row.className = `message-row ${msg.role}`;

      const avatar = document.createElement("div");
      avatar.className = "avatar";
      avatar.textContent = msg.role === "user" ? "👤" : "⚖️";

      const bubble = document.createElement("div");
      bubble.className = "bubble";

      if (msg.attachments && msg.attachments.length > 0) {
        const attachWrap = document.createElement("div");
        attachWrap.className = "msg-attachments";
        msg.attachments.forEach((name) => {
          const tag = document.createElement("span");
          tag.className = "msg-file-tag";
          tag.textContent = `${getFileIcon(name)} ${name}`;
          attachWrap.appendChild(tag);
        });
        bubble.appendChild(attachWrap);
      }

      const content = document.createElement("div");
      content.className = "bubble-content";
      if (msg.loading) {
        content.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;
      } else {
        content.innerHTML = renderMarkdown(msg.content);
      }
      bubble.appendChild(content);

      if (msg.englishQuery && msg.language && msg.language !== "English") {
        const transNote = document.createElement("div");
        transNote.className = "translation-note";
        transNote.textContent = `Search query translated (${msg.language} → English): "${msg.englishQuery}"`;
        bubble.appendChild(transNote);
      }

      if (msg.sources && msg.sources.length > 0) {
        const drawer = document.createElement("details");
        drawer.className = "sources-drawer";
        const summary = document.createElement("summary");
        summary.textContent = `📚 View Cited Sources & Excerpts (${msg.sources.length})`;
        drawer.appendChild(summary);

        const list = document.createElement("div");
        list.className = "sources-list";
        msg.sources.forEach((src, idx) => {
          const item = document.createElement("div");
          item.className = "source-item";
          const prefix = src.is_uploaded ? "📎 Uploaded" : "📜 Act";
          item.innerHTML = `
            <div class="source-meta">
              <strong>Source ${idx + 1}:</strong>
              <span>${prefix}: <strong>${escapeHtml(src.title || src.source)}</strong></span>
              <span class="badge">Page ${escapeHtml(src.page)}</span>
              <span class="muted">Relevance: ${escapeHtml(src.score)}</span>
            </div>
            ${src.text ? `<div class="source-excerpt">"${escapeHtml(src.text)}"</div>` : ""}
          `;
          list.appendChild(item);
        });
        drawer.appendChild(list);
        bubble.appendChild(drawer);
      }

      row.appendChild(avatar);
      row.appendChild(bubble);
      chatMessages.appendChild(row);
    });

    // Welcome extras on fresh conversation
    if (messages.length <= 1 && !isGenerating) {
      const extras = document.createElement("div");
      extras.className = "welcome-extras";

      if (indexedActs.length > 0) {
        const details = document.createElement("details");
        details.className = "acts-expander";
        details.open = true;
        details.innerHTML = `
          <summary>📜 View All Available Acts in Knowledge Base (${indexedActs.length})</summary>
          <div class="acts-grid">
            ${indexedActs
              .map(
                (act) => `
                  <div class="act-pill">
                    <span class="act-title">✅ ${escapeHtml(act.title)}</span>
                    <span class="act-file">${escapeHtml(act.filename)}</span>
                  </div>
                `
              )
              .join("")}
          </div>
        `;
        extras.appendChild(details);
      }

      const sugTitle = document.createElement("div");
      sugTitle.className = "suggestions-title";
      sugTitle.textContent = "💡 Suggested Questions to get started:";
      extras.appendChild(sugTitle);

      const sugGrid = document.createElement("div");
      sugGrid.className = "suggestions-grid";
      SUGGESTED_QUESTIONS.forEach((question) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "suggestion-btn";
        btn.textContent = `👉 ${question}`;
        btn.addEventListener("click", () => {
          queryInput.value = question;
          autoResizeInput();
          updateSendButtonState();
          sendQuery();
        });
        sugGrid.appendChild(btn);
      });
      extras.appendChild(sugGrid);
      chatMessages.appendChild(extras);
    }

    downloadBtn.disabled = messages.length <= 1;
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function renderSessionFiles(files) {
    if (!files || files.length === 0) {
      sessionDocsSection.classList.add("hidden");
      sessionDocsList.innerHTML = "";
      return;
    }
    sessionDocsSection.classList.remove("hidden");
    sessionDocsList.innerHTML = files
      .map(
        (f) => `
          <li>
            <span class="act-title">${getFileIcon(f.filename)} ${escapeHtml(f.filename)}</span>
            <span class="act-file">${f.kind === "image" ? "Multimodal image" : `${f.chunks} indexed chunks`}</span>
          </li>
        `
      )
      .join("");
  }

  // API Calls
  async function loadActs() {
    try {
      const resp = await fetch("/api/acts");
      if (!resp.ok) throw new Error("Failed to load acts");
      const data = await resp.json();
      indexedActs = data.acts || [];

      if (indexedActs.length === 0) {
        actsList.innerHTML = `<li class="muted">No PDFs found in data/pdfs/</li>`;
      } else {
        actsList.innerHTML = indexedActs
          .map(
            (act) => `
              <li>
                <span class="act-title">📜 ${escapeHtml(act.title)}</span>
                <span class="act-file">${escapeHtml(act.filename)}</span>
              </li>
            `
          )
          .join("");
      }
      renderMessages();
    } catch {
      actsList.innerHTML = `<li class="muted">Could not load indexed acts.</li>`;
    }
  }

  async function sendQuery() {
    if (isGenerating || isTranscribing) return;
    clearError();

    const text = queryInput.value.trim();
    const filesToSend = [...stagedFiles];
    if (!text && filesToSend.length === 0) return;

    const selectedLanguage = languageSelect.value;
    const displayText =
      text || "Analyze the attached legal document(s) and summarize the key points.";

    // Push user message and loading assistant message
    messages.push({
      role: "user",
      content: displayText,
      attachments: filesToSend.map((f) => f.name),
      sources: [],
    });
    messages.push({
      role: "assistant",
      content: "",
      loading: true,
      sources: [],
    });

    // Clear input and staged files right away
    queryInput.value = "";
    autoResizeInput();
    stagedFiles = [];
    renderFileChips();

    isGenerating = true;
    sendArrow.classList.add("hidden");
    sendSpinner.classList.remove("hidden");
    updateSendButtonState();
    setStatus("Generating...", true);
    renderMessages();

    const formData = new FormData();
    formData.append("message", text);
    formData.append("language", selectedLanguage);
    formData.append("top_k", topKSlider.value);
    formData.append("session_id", sessionId);
    filesToSend.forEach((file) => formData.append("files", file, file.name));

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        body: formData,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Failed to generate answer.");
      }

      messages[messages.length - 1] = {
        role: "assistant",
        content: data.answer,
        sources: data.sources || [],
        language: data.language,
        englishQuery: data.english_query,
      };

      if (data.session_files) {
        renderSessionFiles(data.session_files);
      }
    } catch (err) {
      messages[messages.length - 1] = {
        role: "assistant",
        content: `⚠️ Error: ${err.message}`,
        sources: [],
      };
      showError(err.message);
    } finally {
      isGenerating = false;
      sendArrow.classList.remove("hidden");
      sendSpinner.classList.add("hidden");
      updateSendButtonState();
      setStatus("Ready", false);
      renderMessages();
      queryInput.focus();
    }
  }

  // Voice Recording & Groq Transcription
  function pickSupportedAudioMime() {
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    for (const mime of candidates) {
      if (window.MediaRecorder && MediaRecorder.isTypeSupported(mime)) {
        return mime;
      }
    }
    return "";
  }

  function stopStreamTracks() {
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
  }

  async function toggleRecording() {
    clearError();

    if (isRecording && mediaRecorder) {
      mediaRecorder.stop();
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
      showError("Voice recording is not supported in this browser or requires a secure (localhost/HTTPS) context.");
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        showError("Microphone permission was denied. Please allow microphone access in your browser settings.");
      } else if (err.name === "NotFoundError") {
        showError("No microphone was detected on this device.");
      } else {
        showError(`Could not access microphone: ${err.message}`);
      }
      return;
    }

    audioChunks = [];
    const mimeType = pickSupportedAudioMime();
    try {
      mediaRecorder = mimeType
        ? new MediaRecorder(mediaStream, { mimeType })
        : new MediaRecorder(mediaStream);
    } catch (err) {
      stopStreamTracks();
      showError(`Could not initialize audio recorder: ${err.message}`);
      return;
    }

    mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        audioChunks.push(event.data);
      }
    };

    mediaRecorder.onstop = async () => {
      isRecording = false;
      micBtn.classList.remove("recording");
      micBtn.setAttribute("aria-pressed", "false");
      stopStreamTracks();

      const recordedMime = mediaRecorder.mimeType || "audio/webm";
      const audioBlob = new Blob(audioChunks, { type: recordedMime });
      audioChunks = [];

      if (audioBlob.size < 500) {
        setStatus("Ready", false);
        showError("Recording was too short. Please try speaking again.");
        return;
      }

      const ext = recordedMime.includes("mp4")
        ? "m4a"
        : recordedMime.includes("ogg")
          ? "ogg"
          : "webm";

      isTranscribing = true;
      micBtn.disabled = true;
      micIcon.classList.add("hidden");
      micSpinner.classList.remove("hidden");
      updateSendButtonState();
      setStatus("Transcribing...", true);

      try {
        const formData = new FormData();
        formData.append("file", audioBlob, `voice_query.${ext}`);
        formData.append("language", languageSelect.value);

        const resp = await fetch("/api/transcribe", {
          method: "POST",
          body: formData,
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || "Audio transcription failed.");
        }

        const transcript = (data.text || "").trim();
        if (!transcript) {
          showError("No speech was detected in the recording.");
        } else {
          const existing = queryInput.value.trim();
          queryInput.value = existing ? `${existing} ${transcript}` : transcript;
          autoResizeInput();
          queryInput.focus();
        }
      } catch (err) {
        showError(err.message);
      } finally {
        isTranscribing = false;
        micBtn.disabled = false;
        micIcon.classList.remove("hidden");
        micSpinner.classList.add("hidden");
        updateSendButtonState();
        setStatus("Ready", false);
      }
    };

    isRecording = true;
    micBtn.classList.add("recording");
    micBtn.setAttribute("aria-pressed", "true");
    setStatus("Listening...", true);
    mediaRecorder.start();
  }

  // Transcript Download & Clear
  function downloadTranscript() {
    const timestamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    const lines = [
      "=".repeat(70),
      "NYAYASAHAY - INDIAN LEGAL-AID ASSISTANT CHAT TRANSCRIPT",
      `Exported on: ${new Date().toLocaleString()}`,
      "=".repeat(70),
      "",
    ];

    messages.forEach((msg) => {
      const label = msg.role === "user" ? "CITIZEN (USER)" : "NYAYASAHAY (LEGAL ASSISTANT)";
      lines.push(`[${label}]`);
      lines.push((msg.content || "").trim());
      if (msg.sources && msg.sources.length > 0) {
        lines.push("\n  CITED SOURCES:");
        msg.sources.forEach((src, idx) => {
          lines.push(
            `  ${idx + 1}. ${src.title || src.source} (File: ${src.source}, Page ${src.page}, Relevance: ${src.score})`
          );
        });
      }
      lines.push("-".repeat(70), "");
    });

    const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `NyayaSahay_Chat_${timestamp}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function clearConversation() {
    clearError();
    const formData = new FormData();
    formData.append("session_id", sessionId);
    try {
      await fetch("/api/session/clear", { method: "POST", body: formData });
    } catch {
      // Ignore network errors when resetting UI state
    }
    stagedFiles = [];
    renderFileChips();
    renderSessionFiles([]);
    initWelcomeMessage();
    renderMessages();
  }

  function initWelcomeMessage() {
    messages = [
      {
        role: "assistant",
        content:
          "Namaste! 🙏 I am your **Indian Legal-Aid Assistant**.\n\n" +
          "Ask questions about Indian statutory laws, attach legal documents (`.pdf`, `.docx`, `.txt`, `.png`, `.jpg`) via the **+** button, choose your preferred **language**, or use **voice input**.",
        sources: [],
      },
    ];
  }

  // Event Listeners
  openSidebarBtn.addEventListener("click", () => sidebar.classList.add("open"));
  closeSidebarBtn.addEventListener("click", () => sidebar.classList.remove("open"));
  dismissErrorBtn.addEventListener("click", clearError);

  topKSlider.addEventListener("input", () => {
    topKValue.textContent = topKSlider.value;
  });

  // Persist language selection in localStorage
  const savedLanguage = localStorage.getItem(LANGUAGE_STORAGE_KEY);
  if (savedLanguage && [...languageSelect.options].some((o) => o.value === savedLanguage)) {
    languageSelect.value = savedLanguage;
  }
  languageSelect.addEventListener("change", () => {
    localStorage.setItem(LANGUAGE_STORAGE_KEY, languageSelect.value);
  });

  attachBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length > 0) {
      addFilesToStage(fileInput.files);
      fileInput.value = "";
    }
  });

  // Drag & Drop support on the composer bar
  ["dragenter", "dragover"].forEach((evt) => {
    composerBar.addEventListener(evt, (e) => {
      e.preventDefault();
      composerBar.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    composerBar.addEventListener(evt, (e) => {
      e.preventDefault();
      composerBar.classList.remove("drag-over");
    });
  });
  composerBar.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length > 0) {
      addFilesToStage(e.dataTransfer.files);
    }
  });

  queryInput.addEventListener("input", () => {
    autoResizeInput();
    updateSendButtonState();
  });

  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!sendBtn.disabled) {
        sendQuery();
      }
    }
  });

  micBtn.addEventListener("click", toggleRecording);
  sendBtn.addEventListener("click", sendQuery);
  downloadBtn.addEventListener("click", downloadTranscript);
  clearBtn.addEventListener("click", clearConversation);

  // Boot
  initWelcomeMessage();
  renderMessages();
  updateSendButtonState();
  loadActs();
})();
