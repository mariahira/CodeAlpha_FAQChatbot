import { useState, useRef, useEffect, useCallback } from "react";

/* ────────────────────────────────
   1. FAQ DATASET
──────────────────────────────── */
const FAQ_DATA = [
  { q: "What is artificial intelligence?", a: "Artificial Intelligence is the simulation of human intelligence in machines." },
  { q: "What is machine learning?", a: "Machine Learning is a subset of AI where systems learn from data." },
  { q: "What is deep learning?", a: "Deep Learning uses neural networks with multiple layers." },
  { q: "What is a chatbot?", a: "A chatbot is a system that simulates human conversation." },
  { q: "What is React?", a: "React is a JavaScript library for building user interfaces." },
  { q: "What is an API?", a: "An API allows communication between different software systems." }
];

/* ────────────────────────────────
   2. NLP PREPROCESSING
──────────────────────────────── */
const STOPWORDS = new Set([
  "a","an","the","is","it","in","of","to","and","or","for","on","are","was",
  "i","you","we","they","what","how","why","when","where","this","that"
]);

function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(w => w && !STOPWORDS.has(w));
}

/* ────────────────────────────────
   3. TF-IDF BUILD
──────────────────────────────── */
function buildTFIDF(docs) {
  const tokenized = docs.map(tokenize);
  const vocab = [...new Set(tokenized.flat())];

  const idf = {};
  vocab.forEach(term => {
    const df = tokenized.filter(doc => doc.includes(term)).length;
    idf[term] = Math.log((docs.length + 1) / (df + 1)) + 1;
  });

  const vectors = tokenized.map(tokens => {
    const tf = {};
    tokens.forEach(t => tf[t] = (tf[t] || 0) + 1);

    const vec = {};
    vocab.forEach(term => {
      const raw = tf[term] || 0;
      vec[term] = raw ? (1 + Math.log(raw)) * idf[term] : 0;
    });

    return vec;
  });

  return { vectors, vocab, idf };
}

/* ────────────────────────────────
   4. COSINE SIMILARITY
──────────────────────────────── */
function cosine(a, b, vocab) {
  let dot = 0, magA = 0, magB = 0;

  vocab.forEach(t => {
    const x = a[t] || 0;
    const y = b[t] || 0;
    dot += x * y;
    magA += x * x;
    magB += y * y;
  });

  return magA && magB ? dot / (Math.sqrt(magA) * Math.sqrt(magB)) : 0;
}

/* ────────────────────────────────
   5. MATCH ENGINE
──────────────────────────────── */
function findBestMatch(query, vectors, vocab, idf, threshold = 0.2) {
  const qTokens = tokenize(query);

  const qTF = {};
  qTokens.forEach(t => qTF[t] = (qTF[t] || 0) + 1);

  const qVec = {};
  vocab.forEach(term => {
    const raw = qTF[term] || 0;
    qVec[term] = raw ? (1 + Math.log(raw)) * (idf[term] || 1) : 0;
  });

  let best = { score: 0, index: -1 };

  vectors.forEach((vec, i) => {
    const score = cosine(qVec, vec, vocab);
    if (score > best.score) {
      best = { score, index: i };
    }
  });

  return best.score >= threshold ? best : null;
}

/* ────────────────────────────────
   6. INIT MODEL
──────────────────────────────── */
const DOCS = FAQ_DATA.map(f => f.q + " " + f.a);
const { vectors, vocab, idf } = buildTFIDF(DOCS);

/* ────────────────────────────────
   7. UI COMPONENT
──────────────────────────────── */
export default function FAQChatbot() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const sendMessage = useCallback(() => {
    if (!input.trim()) return;

    const userMsg = { role: "user", text: input };

    const match = findBestMatch(input, vectors, vocab, idf);

    const botMsg = match
      ? {
          role: "bot",
          text: FAQ_DATA[match.index].a,
          score: (match.score * 100).toFixed(0)
        }
      : {
          role: "bot",
          text: "No matching FAQ found. Try rephrasing your question.",
          score: 0
        };

    setMessages(prev => [...prev, userMsg, botMsg]);
    setInput("");
  }, [input]);

  return (
    <div style={{
      height: "100vh",
      display: "flex",
      justifyContent: "center",
      alignItems: "center",
      background: "#0f172a",
      fontFamily: "Arial"
    }}>
      
      <div style={{
        width: "420px",
        height: "85vh",
        display: "flex",
        flexDirection: "column",
        background: "#111827",
        borderRadius: "16px",
        overflow: "hidden",
        boxShadow: "0 10px 40px rgba(0,0,0,0.5)"
      }}>

        {/* Header */}
        <div style={{
          padding: "14px",
          background: "#1f2937",
          color: "white",
          fontWeight: "bold",
          textAlign: "center"
        }}>
          FAQ Chatbot (TF-IDF NLP Engine)
        </div>

        {/* Chat */}
        <div style={{
          flex: 1,
          padding: "12px",
          overflowY: "auto",
          display: "flex",
          flexDirection: "column",
          gap: "10px"
        }}>
          {messages.map((m, i) => (
            <div key={i} style={{
              alignSelf: m.role === "user" ? "flex-end" : "flex-start",
              background: m.role === "user" ? "#3b82f6" : "#374151",
              color: "white",
              padding: "10px 12px",
              borderRadius: "12px",
              maxWidth: "80%",
              fontSize: "14px"
            }}>
              <div>{m.text}</div>

              {m.role === "bot" && (
                <div style={{
                  fontSize: "10px",
                  marginTop: "4px",
                  opacity: 0.7
                }}>
                  Confidence: {m.score}%
                </div>
              )}
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        {/* Input */}
        <div style={{
          display: "flex",
          padding: "10px",
          background: "#1f2937",
          gap: "8px"
        }}>
          <input
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => e.key === "Enter" && sendMessage()}
            placeholder="Ask something..."
            style={{
              flex: 1,
              padding: "10px",
              borderRadius: "10px",
              border: "none",
              outline: "none"
            }}
          />

          <button
            onClick={sendMessage}
            style={{
              padding: "10px 14px",
              background: "#3b82f6",
              color: "white",
              border: "none",
              borderRadius: "10px",
              cursor: "pointer"
            }}
          >
            Send
          </button>
        </div>

      </div>
    </div>
  );
}