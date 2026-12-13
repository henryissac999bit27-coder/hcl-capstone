const { useEffect, useRef, useState } = React;

function makeRequestId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function authHeaders(token, extra = {}) {
  return token
    ? { ...extra, Authorization: `Bearer ${token}` }
    : { ...extra };
}

function sourceViewUrl(sourcePath, pageNumber) {
  const base = `/sources/view?file=${encodeURIComponent(sourcePath)}`;
  if (typeof pageNumber === "number" && sourcePath.toLowerCase().endsWith(".pdf")) {
    return `${base}#page=${pageNumber}`;
  }
  return base;
}

function apiUrl(apiBase, path) {
  const cleanBase = (apiBase || "").trim().replace(/\/+$/, "");
  return cleanBase ? `${cleanBase}${path}` : path;
}

function Icon({ name, size = 20 }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": true,
  };
  if (name === "spark") {
    return (
      <svg {...common}>
        <path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z" />
        <path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z" />
      </svg>
    );
  }
  if (name === "send") {
    return (
      <svg {...common}>
        <path d="m21 3-7.5 18-3.8-7.7L2 9.5 21 3Z" />
        <path d="M9.7 13.3 14 9" />
      </svg>
    );
  }
  if (name === "stop") {
    return (
      <svg {...common} fill="currentColor" stroke="none">
        <rect x="6" y="6" width="12" height="12" rx="2.5" />
      </svg>
    );
  }
  if (name === "file") {
    return (
      <svg {...common}>
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
        <path d="M14 2v6h6M8 13h8M8 17h8" />
      </svg>
    );
  }
  if (name === "external") {
    return (
      <svg {...common}>
        <path d="M14 3h7v7" />
        <path d="M10 14 21 3" />
        <path d="M21 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5" />
      </svg>
    );
  }
  if (name === "plus") {
    return (
      <svg {...common}>
        <path d="M12 5v14M5 12h14" />
      </svg>
    );
  }
  if (name === "trash") {
    return (
      <svg {...common}>
        <path d="M3 6h18" />
        <path d="M8 6V4h8v2" />
        <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
      </svg>
    );
  }
  if (name === "logout") {
    return (
      <svg {...common}>
        <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
        <path d="M16 17l5-5-5-5" />
        <path d="M21 12H9" />
      </svg>
    );
  }
  if (name === "thumbsUp") {
    return (
      <svg {...common}>
        <path d="M7 10v12" />
        <path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
      </svg>
    );
  }
  if (name === "thumbsDown") {
    return (
      <svg {...common}>
        <path d="M17 14V2" />
        <path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z" />
      </svg>
    );
  }
  return null;
}

function AnswerText({ text }) {
  const cleaned = (text || "").replace(/\s*\[\d+\]/g, "");
  return <div className="answer">{cleaned}</div>;
}

function AnswerFeedback({ message, onRate }) {
  const { feedback, feedbackSaving, feedbackError } = message;
  return (
    <div className="feedback" aria-label="Rate this answer">
      <span className="feedbacklabel">Was this helpful?</span>
      <div className="ratebuttons">
        <button
          type="button"
          className={`ratebtn ${feedback === "like" ? "liked" : ""}`}
          onClick={() => onRate("like")}
          disabled={feedbackSaving}
          aria-label="Like this answer"
          aria-pressed={feedback === "like"}
          title="Thumbs up (Like)"
        >
          <Icon name="thumbsUp" size={15} />
          <span>Like</span>
        </button>
        <button
          type="button"
          className={`ratebtn ${feedback === "dislike" ? "disliked" : ""}`}
          onClick={() => onRate("dislike")}
          disabled={feedbackSaving}
          aria-label="Dislike this answer"
          aria-pressed={feedback === "dislike"}
          title="Thumbs down (Dislike)"
        >
          <Icon name="thumbsDown" size={15} />
          <span>Dislike</span>
        </button>
      </div>
      {feedbackSaving && <span className="ratestatus">Saving...</span>}
      {!feedbackSaving && feedback && !feedbackError && (
        <span className="ratestatus saved">
          {feedback === "like" ? "Saved: Liked" : "Saved: Disliked"}
        </span>
      )}
      {feedbackError && (
        <span className="ratestatus error" role="alert">
          {feedbackError}
        </span>
      )}
    </div>
  );
}

function Citations({ sources }) {
  const visibleSources = (sources || []).filter(
    (source) =>
      typeof source.score !== "number" ||
      Math.round(Math.max(0, Math.min(1, source.score)) * 100) > 0
  );
  if (!visibleSources.length) return null;
  return (
    <section className="sources" aria-label="Relevant sources">
      <div className="sourceshead">
        <span className="line" />
        <span>Sources</span>
        <span className="count">{visibleSources.length}</span>
      </div>

      <div className="sourcelist">
        {visibleSources.map((source) => (
          <details className="sourcebox" key={`${source.citation}-${source.source}-${source.passage}`}>
            <summary>
              <span className="refnum">[{source.citation}]</span>
              <Icon name="file" size={16} />
              <span className="sourcename" title={source.source}>{source.source}</span>
              {typeof source.page_number === "number" && (
                <span className="passagelabel">
                  {source.source.toLowerCase().endsWith(".pptx")
                    ? `Slide ${source.page_number}`
                    : `Page ${source.page_number}`}
                </span>
              )}
              <a
                className="openlink"
                href={sourceViewUrl(source.source, source.page_number)}
                target="_blank"
                rel="noopener noreferrer"
                onClick={(event) => event.stopPropagation()}
              >
                Open <Icon name="external" size={12} />
              </a>
            </summary>
            <p>{source.text}</p>
          </details>
        ))}
      </div>
    </section>
  );
}

async function readJsonSafely(response) {
  const text = await response.text();
  try {
    return JSON.parse(text);
  } catch {
    if (response.status === 524 || response.status === 504) {
      throw new Error(
        `Request timed out (HTTP ${response.status}). Please try again.`
      );
    }
    throw new Error(`Server returned an unexpected response (HTTP ${response.status}).`);
  }
}

function AuthScreen({ apiBase, onAuthenticated }) {
  const [mode, setMode] = useState("signin");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [authError, setAuthError] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    if (submitting) return;
    setAuthError("");
    setSubmitting(true);

    try {
      const path = mode === "signup" ? "/auth/signup" : "/auth/signin";
      const body = mode === "signup"
        ? { name: name.trim(), email: email.trim(), password }
        : { email: email.trim(), password };
      const response = await fetch(apiUrl(apiBase, path), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const payload = await readJsonSafely(response);
      if (!response.ok) {
        throw new Error(payload.detail || "Authentication failed.");
      }
      onAuthenticated(payload.user, payload.token);
    } catch (err) {
      setAuthError(err.message || "Could not sign in.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="loginpage">
      <div className="logincard">
        <div className="loginbrand">
          <div className="logo"><Icon name="spark" size={22} /></div>
          <div>
            <div className="brandname">AI-Pedia</div>
            <div className="tagline">AI KNOWLEDGE ASSISTANT</div>
          </div>
        </div>

        <h1 className="logintitle">
          {mode === "signin" ? "Welcome back" : "Create your account"}
        </h1>
        <p className="loginsubtitle">
          {mode === "signin"
            ? "Sign in to continue your saved AI conversations and explore documents."
            : "Sign up to save your conversation history and cited AI sources."}
        </p>

        <div className="tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "signin"}
            className={`tab ${mode === "signin" ? "active" : ""}`}
            onClick={() => {
              setMode("signin");
              setAuthError("");
            }}
          >
            Sign in
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "signup"}
            className={`tab ${mode === "signup" ? "active" : ""}`}
            onClick={() => {
              setMode("signup");
              setAuthError("");
            }}
          >
            Sign up
          </button>
        </div>

        <form className="loginform" onSubmit={handleSubmit}>
          {mode === "signup" && (
            <label className="field">
              <span>Full name</span>
              <input
                type="text"
                placeholder="Your name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                maxLength={120}
              />
            </label>
          )}
          <label className="field">
            <span>Email address</span>
            <input
              type="email"
              placeholder="you@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
              maxLength={254}
            />
          </label>
          <label className="field">
            <span>Password</span>
            <input
              type="password"
              placeholder={mode === "signup" ? "At least 6 characters" : "Enter your password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              minLength={mode === "signup" ? 6 : 1}
              maxLength={256}
            />
          </label>

          {authError && (
            <div className="errormsg" role="alert">{authError}</div>
          )}

          <button className="submitbtn" type="submit" disabled={submitting}>
            {submitting
              ? "Please wait..."
              : mode === "signin"
                ? "Sign in to AI-Pedia"
                : "Create account"}
          </button>
        </form>
      </div>
    </main>
  );
}

function App() {
  const [apiBase, setApiBase] = useState("");
  const [user, setUser] = useState(null);
  const [authToken, setAuthToken] = useState("");
  const [conversations, setConversations] = useState([]);
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const endRef = useRef(null);
  const inputRef = useRef(null);
  const abortControllerRef = useRef(null);
  const activeRequestIdRef = useRef(null);

  useEffect(() => {
    try {
      window.localStorage.removeItem("ai_pedia_token");
    } catch {
      // Ignore storage cleanup errors
    }
    fetch("/client-config")
      .then((res) => (res.ok ? res.json() : {}))
      .then((cfg) => {
        if (cfg && typeof cfg.api_base_url === "string") {
          setApiBase(cfg.api_base_url);
        }
      })
      .catch(() => {});
  }, []);

  async function refreshConversations(tokenOverride = authToken) {
    if (!tokenOverride) return;
    try {
      const res = await fetch(apiUrl(apiBase, "/conversations"), {
        headers: authHeaders(tokenOverride),
      });
      if (res.ok) {
        const data = await res.json();
        setConversations(data.conversations || []);
      }
    } catch {
      // Ignore transient refresh failures
    }
  }

  useEffect(() => {
    if (user && authToken) {
      refreshConversations(authToken);
    } else {
      setConversations([]);
      setActiveConversationId(null);
      setMessages([]);
    }
  }, [user, authToken]);

  useEffect(() => {
    if (endRef.current) {
      endRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages, loading]);

  async function openConversation(conversationId) {
    if (loading) {
      await stopGenerating();
    }
    setError("");
    try {
      const res = await fetch(
        apiUrl(apiBase, `/conversations/${encodeURIComponent(conversationId)}`),
        {
          headers: authHeaders(authToken),
        }
      );
      const data = await readJsonSafely(res);
      if (!res.ok) {
        throw new Error(data.detail || "Could not load conversation.");
      }
      setActiveConversationId(data.id);
      setMessages(
        (data.messages || []).map((msg) => ({
          messageId: msg.message_id,
          question: msg.question,
          answer: msg.answer,
          stopped: Boolean(msg.stopped),
          sources: msg.sources || [],
          feedback: msg.feedback ?? null,
          feedbackSaving: false,
          feedbackError: "",
        }))
      );
    } catch (err) {
      setError(err.message || "Could not open saved conversation.");
    }
  }

  async function removeConversation(event, conversationId) {
    event.stopPropagation();
    try {
      const res = await fetch(
        apiUrl(apiBase, `/conversations/${encodeURIComponent(conversationId)}`),
        {
          method: "DELETE",
          headers: authHeaders(authToken),
        }
      );
      if (res.ok) {
        setConversations((prev) => prev.filter((c) => c.id !== conversationId));
        if (activeConversationId === conversationId) {
          setActiveConversationId(null);
          setMessages([]);
        }
      }
    } catch {
      // Ignore delete error
    }
  }

  async function handleSignOut() {
    if (loading) {
      await stopGenerating();
    }
    try {
      await fetch(apiUrl(apiBase, "/auth/signout"), {
        method: "POST",
        headers: authHeaders(authToken),
      });
    } catch {
      // Ignore signout error
    }
    setAuthToken("");
    setUser(null);
  }

  async function ask(event) {
    event.preventDefault();
    const text = question.trim();
    if (!text || loading) return;

    const history = messages
      .filter((msg) => !msg.stopped)
      .flatMap(({ question: asked, answer }) => [
        { role: "user", content: asked },
        ...(answer ? [{ role: "assistant", content: answer }] : []),
      ])
      .slice(-20);

    const requestId = makeRequestId();
    const controller = new AbortController();
    abortControllerRef.current = controller;
    activeRequestIdRef.current = requestId;

    setMessages((current) => [
      ...current,
      {
        messageId: requestId,
        question: text,
        answer: "",
        sources: [],
        pending: true,
        streaming: true,
        requestId,
      },
    ]);
    setQuestion("");
    setError("");
    setLoading(true);

    let timedOut = false;
    let watchdogId = null;
    const resetWatchdog = () => {
      if (watchdogId !== null) clearTimeout(watchdogId);
      watchdogId = setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, 60000);
    };

    try {
      resetWatchdog();
      const response = await fetch(apiUrl(apiBase, "/ask/stream"), {
        method: "POST",
        headers: authHeaders(authToken, { "Content-Type": "application/json" }),
        body: JSON.stringify({
          question: text,
          history,
          request_id: requestId,
          conversation_id: activeConversationId,
        }),
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        const payload = await readJsonSafely(response);
        throw new Error(payload.detail || "AI-Pedia could not answer right now.");
      }
      resetWatchdog();

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let receivedDone = false;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        resetWatchdog();
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split(/\r?\n\r?\n/);
        buffer = events.pop() || "";
        
        for (const rawEvent of events) {
          const line = rawEvent
            .split(/\r?\n/)
            .find((part) => part.startsWith("data: "));
          if (!line) continue;
          const evt = JSON.parse(line.slice(6));

          if (evt.type === "error") {
            throw new Error(evt.detail || "AI-Pedia could not answer right now.");
          }

          if (evt.type === "sources") {
            setMessages((current) =>
              current.map((msg, idx) =>
                idx === current.length - 1
                  ? {
                      ...msg,
                      messageId: evt.message_id || msg.messageId,
                      sources: evt.sources || [],
                    }
                  : msg
              )
            );
          } else if (evt.type === "token") {
            setMessages((current) =>
              current.map((msg, idx) =>
                idx === current.length - 1
                  ? {
                      ...msg,
                      pending: false,
                      answer: `${msg.answer || ""}${evt.text || ""}`,
                    }
                  : msg
              )
            );
          } else if (evt.type === "done") {
            receivedDone = true;
            if (evt.conversation_id) {
              setActiveConversationId(evt.conversation_id);
            }
            setMessages((current) =>
              current.map((msg, idx) =>
                idx === current.length - 1
                  ? {
                      messageId: evt.message_id || msg.messageId,
                      question: text,
                      answer: evt.answer,
                      stopped: Boolean(evt.stopped),
                      sources: evt.sources || msg.sources || [],
                      feedback: null,
                      feedbackSaving: false,
                      feedbackError: "",
                      pending: false,
                      streaming: false,
                    }
                  : msg
              )
            );
            refreshConversations();
          }
        }
      }
      if (!receivedDone) {
        throw new Error("Connection closed before the answer completed. Please try again.");
      }
    } catch (requestError) {
      if (timedOut) {
        setMessages((current) => current.filter((message) => !message.pending && !message.streaming));
        setError("Connection timed out while waiting for AI-Pedia. Please check the server logs and try again.");
      } else if (requestError.name === "AbortError") {
        setMessages((current) =>
          current.map((message, index) =>
            index === current.length - 1
              ? {
                  messageId: message.messageId || makeRequestId(),
                  question: text,
                  answer: message.answer
                    ? `${message.answer}\n\n[Generation stopped.]`
                    : "Generation stopped.",
                  stopped: true,
                  sources: message.sources || [],
                  pending: false,
                  streaming: false,
                }
              : message
          )
        );
      } else {
        setMessages((current) => current.filter((message) => !message.pending && !message.streaming));
        setError(requestError.message || "Unable to connect to AI-Pedia.");
      }
    } finally {
      if (watchdogId !== null) clearTimeout(watchdogId);
      abortControllerRef.current = null;
      activeRequestIdRef.current = null;
      setLoading(false);
      if (inputRef.current) {
        inputRef.current.focus();
      }
    }
  }

  async function stopGenerating() {
    if (!loading) return;
    const requestId = activeRequestIdRef.current;
    if (requestId) {
      try {
        await fetch(apiUrl(apiBase, "/stop"), {
          method: "POST",
          headers: authHeaders(authToken, { "Content-Type": "application/json" }),
          body: JSON.stringify({ request_id: requestId }),
        });
      } catch {
        // Ignore network errors during stop signal
      }
    }
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
  }

  async function rateAnswer(messageIndex, selectedFeedback) {
    const target = messages[messageIndex];
    if (!target || target.pending || target.stopped || target.feedbackSaving) return;

    const previousFeedback = target.feedback ?? null;
    const nextFeedback = previousFeedback === selectedFeedback ? null : selectedFeedback;

    setMessages((current) =>
      current.map((message, index) =>
        index === messageIndex
          ? { ...message, feedback: nextFeedback, feedbackSaving: true, feedbackError: "" }
          : message
      )
    );

    try {
      const response = await fetch(apiUrl(apiBase, "/feedback"), {
        method: "POST",
        headers: authHeaders(authToken, { "Content-Type": "application/json" }),
        body: JSON.stringify({
          message_id: target.messageId,
          feedback: nextFeedback,
          question: target.question,
          answer: target.answer,
        }),
      });
      const payload = await readJsonSafely(response);
      if (!response.ok) {
        throw new Error(payload.detail || "Could not save feedback.");
      }
      setMessages((current) =>
        current.map((message, index) =>
          index === messageIndex
            ? {
                ...message,
                feedback: payload.record ? payload.record.feedback : nextFeedback,
                feedbackSaving: false,
              }
            : message
        )
      );
    } catch (feedbackErr) {
      setMessages((current) =>
        current.map((message, index) =>
          index === messageIndex
            ? {
                ...message,
                feedback: previousFeedback,
                feedbackSaving: false,
                feedbackError: feedbackErr.message || "Could not save feedback.",
              }
            : message
        )
      );
    }
  }

  function startNewChat() {
    if (loading) {
      stopGenerating();
    }
    setActiveConversationId(null);
    setMessages([]);
    setError("");
    setQuestion("");
    if (inputRef.current) {
      inputRef.current.focus();
    }
  }

  if (!user) {
    return (
      <AuthScreen
        apiBase={apiBase}
        onAuthenticated={(signedInUser, token) => {
          setAuthToken(token || "");
          setUser(signedInUser);
        }}
      />
    );
  }

  const hasMessages = messages.length > 0;
  const userInitial = (user.name || user.email || "U").trim().charAt(0).toUpperCase();

  return (
    <main className="page">
      <aside className="sidebar">
        <div className="brand">
          <div className="logo"><Icon name="spark" size={22} /></div>
          <div>
            <div className="brandname">AI-Pedia</div>
            <div className="tagline">AI KNOWLEDGE ASSISTANT</div>
          </div>
        </div>

        <button className="newbtn" onClick={startNewChat} type="button">
          <Icon name="plus" size={18} />
          <span>New conversation</span>
        </button>

        <div className="kbstatus">
          <span className="dot" />
          <span>AI knowledge base connected</span>
        </div>

        <div className="history" aria-label="Saved conversations">
          <div className="historytitle">Saved conversations</div>
          {conversations.length === 0 ? (
            <div className="historyempty">Your conversations will be saved here.</div>
          ) : (
            <div className="historylist">
              {conversations.map((conv) => (
                <div
                  key={conv.id}
                  className={`chatitem ${conv.id === activeConversationId ? "active" : ""}`}
                >
                  <button
                    type="button"
                    className="chatopen"
                    onClick={() => openConversation(conv.id)}
                    title={conv.title}
                  >
                    <span className="chatname">{conv.title}</span>
                  </button>
                  <button
                    type="button"
                    className="chatdelete"
                    aria-label={`Delete ${conv.title}`}
                    title="Delete conversation"
                    onClick={(event) => removeConversation(event, conv.id)}
                  >
                    <Icon name="trash" size={13} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="footer">
          <div className="smallavatar">{userInitial}</div>
          <div className="userinfo">
            <strong>{user.name}</strong>
            <small title={user.email}>{user.email}</small>
          </div>
          <button
            type="button"
            className="logoutbtn"
            onClick={handleSignOut}
            title="Sign out"
            aria-label="Sign out"
          >
            <Icon name="logout" size={15} />
          </button>
        </div>
      </aside>

      <section className="main">
        <header className="topbar">
          <div className="mobilebrand">
            <div className="logo"><Icon name="spark" size={19} /></div>
            AI-Pedia
          </div>
          <div className="onlinestatus"><span className="dot" /> Online</div>
        </header>

        <div className={`chatarea ${hasMessages ? "scrollable" : "welcomewrap"}`}>
          {!hasMessages ? (
            <div className="welcome">
              <div className="welcomeicon"><Icon name="spark" size={27} /></div>
              <div className="eyebrow">EXPLORE AI CONCEPTS IN CONVERSATION</div>
              <h1>What would you like<br />to understand?</h1>
              <p>
                Ask a question about AI concepts, models, and papers. Answers are grounded in your AI knowledge base, with clickable sources included.
              </p>
              <button
                className="samplebtn"
                type="button"
                onClick={() => {
                  setQuestion("What are the major concepts in AI?");
                  if (inputRef.current) inputRef.current.focus();
                }}
              >
                <span>Try asking</span>
                <strong>What are the major concepts in AI?</strong>
                <span className="arrow">↗</span>
              </button>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message, index) => (
                <article className="exchange" key={`${message.messageId || index}-${index}`}>
                  <div className="userrow">
                    <div className="useravatar">{userInitial}</div>
                    <div>
                      <div className="author">You</div>
                      <p>{message.question}</p>
                    </div>
                  </div>
                  <div className="botrow">
                    <div className="botavatar"><Icon name="spark" size={17} /></div>
                    <div className="botbody">
                      <div className="author">AI-Pedia</div>
                      {message.pending && !message.answer && (
                        <div className="loadingdots">
                          <span /><span /><span />
                          Searching AI knowledge base and preparing an answer
                        </div>
                      )}
                      {message.stopped ? (
                        <div className="stopped">{message.answer}</div>
                      ) : (
                        <>
                          {message.answer && (
                            <AnswerText text={message.answer} />
                          )}
                          {!message.streaming && !message.pending && message.answer && (
                            <>
                              <AnswerFeedback
                                message={message}
                                onRate={(choice) => rateAnswer(index, choice)}
                              />
                              <Citations sources={message.sources} />
                            </>
                          )}
                        </>
                      )}
                    </div>
                  </div>
                </article>
              ))}
              <div ref={endRef} />
            </div>
          )}
        </div>

        <div className="inputarea">
          {error && <div className="errormsg" role="alert">{error}</div>}
          <form className="inputbox" onSubmit={ask}>
            <textarea
              ref={inputRef}
              aria-label="Ask an AI question"
              placeholder="Ask a question about AI concepts..."
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form.requestSubmit();
                }
              }}
              rows={1}
              maxLength={4000}
              disabled={loading}
            />
            {loading ? (
              <button
                className="stopbtn"
                type="button"
                onClick={stopGenerating}
                aria-label="Stop generating"
                title="Stop generating"
              >
                <Icon name="stop" size={17} />
              </button>
            ) : (
              <button
                className="sendbtn"
                type="submit"
                disabled={!question.trim()}
                aria-label="Send question"
              >
                <Icon name="send" size={19} />
              </button>
            )}
          </form>
          <div className="footnote">
            AI-Pedia maintains conversation memory and saves your chats with clickable sources.
          </div>
        </div>
      </section>
    </main>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
