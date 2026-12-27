from datetime import datetime
import os
import re
import sqlite3
import threading
import uuid
import learning_engine
from learning_engine import extract_memories, select_relevant_memories
from mentor_engine import build_mentor_prompt
import requests
import streamlit as st

DB = "local_memory.db"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
ZEP_API_URL = os.getenv("ZEP_API_URL", "https://api.getzep.com/api/v2").rstrip(
    "/"
)
ZEP_USER_ID = os.getenv("ZEP_USER_ID", "student_default")

st.set_page_config(
    page_title="AI Mentor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    #MainMenu, footer, header {visibility: hidden;}
    .stApp { background: #212121; }
    [data-testid="stSidebar"] { background: #171717; border-right: 1px solid #303030; }
    [data-testid="stSidebar"] button {
        width: 100%; text-align: left; border-radius: 9px;
        border: 1px solid transparent; background: transparent; color: #e5e5e5;
    }
    [data-testid="stSidebar"] button:hover { background: #303030; border-color: #444; }
    .main-title { font-size: 25px; font-weight: 650; color: #eeeeee; letter-spacing: -0.5px; }
    .subtitle { color: #999999; font-size: 13px; }
    [data-testid="stChatMessage"] { background: transparent; border: none; padding: 12px 0; }
    [data-testid="stChatInput"] { border-radius: 18px; }
    [data-testid="stChatInput"] textarea { color: #eeeeee; }
    .stMarkdown { color: #eeeeee; }
    .stButton button { border-radius: 10px; }
    .block-container { max-width: 900px; padding-top: 2rem; padding-bottom: 7rem; }
    .stSpinner > div { border-top-color: #aaaaaa; }
</style>
""",
    unsafe_allow_html=True,
)


def sync_learning_engine_config():
  learning_engine.OLLAMA = OLLAMA_URL
  learning_engine.MODEL = OLLAMA_MODEL


def db():
  return sqlite3.connect(DB, check_same_thread=False)


def make_chat_title(prompt):
  title = " ".join((prompt or "").strip().split())
  if not title:
    return "New Chat"
  if len(title) > 38:
    title = title[:38].rsplit(" ", 1)[0].rstrip(" ,.:;!?-") or title[:38]
    title += "…"
  return title


def _norm_text(text):
  return re.sub(r"\s+", " ", (text or "").strip().lower())


def _clean_topic_phrase(phrase):
  cleaned = re.sub(r"\s+", " ", str(phrase or "").strip(" .,!?\t\r\n")).lower()
  cleaned = re.sub(
      r"\b(?:mein|me|ka|ke|ki|ko|se|hai|hain|hun|hoon)\s*$", "", cleaned
  ).strip()
  cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned).strip()
  return cleaned


def clean_duplicate_memories_bg(con):
  rows = con.execute("SELECT id, content FROM memories ORDER BY id ASC").fetchall()
  seen = {}
  for mid, content in rows:
    key = _norm_text(content)
    if not key:
      continue
    if key not in seen:
      seen[key] = int(mid)
      continue
    keep_id, dup_id = seen[key], int(mid)
    usage = con.execute(
        "SELECT use_count, helpful_count, unhelpful_count FROM memory_usage"
        " WHERE memory_id = ?",
        (dup_id,),
    ).fetchone()
    if usage:
      con.execute(
          "INSERT INTO memory_usage(memory_id, use_count, helpful_count,"
          " unhelpful_count) VALUES (?, ?, ?, ?) ON CONFLICT(memory_id) DO"
          " UPDATE SET use_count = memory_usage.use_count + excluded.use_count,"
          " helpful_count = memory_usage.helpful_count +"
          " excluded.helpful_count, unhelpful_count ="
          " memory_usage.unhelpful_count + excluded.unhelpful_count",
          (
              keep_id,
              int(usage[0] or 0),
              int(usage[1] or 0),
              int(usage[2] or 0),
          ),
      )
      con.execute("DELETE FROM memory_usage WHERE memory_id = ?", (dup_id,))
    con.execute(
        "INSERT OR IGNORE INTO message_memories(message_id, memory_id) SELECT"
        " message_id, ? FROM message_memories WHERE memory_id = ?",
        (keep_id, dup_id),
    )
    con.execute("DELETE FROM message_memories WHERE memory_id = ?", (dup_id,))
    con.execute("DELETE FROM memories WHERE id = ?", (dup_id,))


def record_evaluation_snapshot_bg(con, chat_id=None):
  total, up, down = con.execute(
      "SELECT COUNT(*), COALESCE(SUM(CASE WHEN rating = 1 THEN 1 ELSE 0 END),"
      " 0), COALESCE(SUM(CASE WHEN rating = 0 THEN 1 ELSE 0 END), 0) FROM"
      " feedback"
  ).fetchone()
  total, up, down = int(total or 0), int(up or 0), int(down or 0)
  helpful_pct = round((up / total * 100.0), 2) if total > 0 else 0.0
  topic_title = "All Chats"
  if chat_id:
    row = con.execute(
        "SELECT COALESCE(NULLIF(TRIM(title), ''), 'Untitled Chat') FROM chats"
        " WHERE id = ?",
        (chat_id,),
    ).fetchone()
    if row and row[0]:
      topic_title = row[0]
  con.execute(
      "INSERT INTO answer_evaluations(evaluated_at, chat_id, topic_title,"
      " total_rated, helpful_count, unhelpful_count, helpful_pct) VALUES (?,"
      " ?, ?, ?, ?, ?, ?)",
      (
          datetime.now().isoformat(),
          chat_id,
          topic_title,
          total,
          up,
          down,
          helpful_pct,
      ),
  )


def setup_db():
  now = datetime.now().isoformat()
  with db() as con:
    con.execute(
        "CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT NOT"
        " NULL DEFAULT 'New Chat', created_at TEXT, updated_at TEXT)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY"
        " AUTOINCREMENT, role TEXT, content TEXT, created_at TEXT, chat_id"
        " TEXT)"
    )
    msg_cols = {
        r[1] for r in con.execute("PRAGMA table_info(messages)").fetchall()
    }
    if "chat_id" not in msg_cols:
      con.execute("ALTER TABLE messages ADD COLUMN chat_id TEXT")
    if (
        con.execute("SELECT COUNT(*) FROM messages WHERE chat_id IS NULL").fetchone()[
            0
        ]
        > 0
    ):
      legacy_id = "legacy_" + uuid.uuid4().hex
      con.execute(
          "INSERT INTO chats(id, title, created_at, updated_at) VALUES (?,"
          " 'Previous Conversation', ?, ?)",
          (legacy_id, now, now),
      )
      con.execute(
          "UPDATE messages SET chat_id = ? WHERE chat_id IS NULL", (legacy_id,)
      )

    con.execute(
        "CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY"
        " AUTOINCREMENT, content TEXT UNIQUE, created_at TEXT, category TEXT"
        " DEFAULT 'background', source_chat_id TEXT)"
    )
    mem_cols = {
        r[1] for r in con.execute("PRAGMA table_info(memories)").fetchall()
    }
    if "category" not in mem_cols:
      con.execute(
          "ALTER TABLE memories ADD COLUMN category TEXT DEFAULT 'background'"
      )
    if "source_chat_id" not in mem_cols:
      con.execute("ALTER TABLE memories ADD COLUMN source_chat_id TEXT")

    con.execute(
        "CREATE TABLE IF NOT EXISTS feedback (message_id INTEGER PRIMARY KEY,"
        " chat_id TEXT, rating INTEGER, created_at TEXT)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS memory_usage (memory_id INTEGER PRIMARY"
        " KEY, use_count INTEGER DEFAULT 0, helpful_count INTEGER DEFAULT 0,"
        " unhelpful_count INTEGER DEFAULT 0, last_used_at TEXT, last_chat_id"
        " TEXT)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS message_memories (message_id INTEGER,"
        " memory_id INTEGER, PRIMARY KEY (message_id, memory_id))"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS answer_evaluations (id INTEGER PRIMARY KEY"
        " AUTOINCREMENT, evaluated_at TEXT, chat_id TEXT, topic_title TEXT,"
        " total_rated INTEGER, helpful_count INTEGER, unhelpful_count"
        " INTEGER, helpful_pct REAL)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS student_profile (user_id TEXT PRIMARY KEY,"
        " level TEXT DEFAULT 'beginner', style TEXT DEFAULT 'step-by-step with"
        " examples', weak_topics TEXT DEFAULT '', updated_at TEXT)"
    )
    con.execute(
        "INSERT OR IGNORE INTO student_profile(user_id, level, style,"
        " weak_topics, updated_at) VALUES (?, 'beginner', 'step-by-step with"
        " examples', '', ?)",
        (ZEP_USER_ID, now),
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages(chat_id)"
    )

    clean_duplicate_memories_bg(con)
    old_chats = con.execute(
        "SELECT id FROM chats WHERE title IS NULL OR TRIM(title) = '' OR title"
        " IN ('Previous Conversation', 'New Chat')"
    ).fetchall()
    for (cid,) in old_chats:
      first_msg = con.execute(
          "SELECT content FROM messages WHERE chat_id = ? AND role = 'user'"
          " ORDER BY id LIMIT 1",
          (cid,),
      ).fetchone()
      if first_msg and first_msg[0]:
        con.execute(
            "UPDATE chats SET title = ? WHERE id = ?",
            (make_chat_title(first_msg[0]), cid),
        )


def update_learner_profile_bg(text):
  low = (text or "").lower()
  if not low.strip():
    return

  level = None
  if any(
      k in low
      for k in (
          "beginner",
          "new to",
          "starting from scratch",
          "shuruat",
          "naya",
      )
  ):
    level = "beginner"
  elif any(
      k in low for k in ("intermediate", "basics clear", "basic clear", "thoda")
  ):
    level = "intermediate"
  elif any(k in low for k in ("advanced", "exam prep", "deep dive")):
    level = "advanced"

  style = None
  if any(k in low for k in ("step by step", "step-by-step")):
    style = "step-by-step"
  elif any(
      k in low for k in ("short notes", "bullet", "concise", "chhote notes")
  ):
    style = "short notes"
  elif "example" in low or "udaharan" in low:
    style = "examples-first"

  weak_candidates = []
  for match in re.findall(
      r"(?:struggle with|difficult(?:y)? in|weak in|confused about|dikkat"
      r" aati|samajh nahi)\s+([a-z0-9_ ,-]{2,60})",
      low,
  ):
    for part in re.split(r"\s*(?:,|and|aur)\s*", match):
      cleaned = _clean_topic_phrase(part)
      if cleaned and len(cleaned) >= 2:
        weak_candidates.append(cleaned)

  with db() as con:
    row = con.execute(
        "SELECT level, style, weak_topics FROM student_profile WHERE user_id = ?",
        (ZEP_USER_ID,),
    ).fetchone()
    cur_lvl, cur_style, cur_weak = (
        row if row else ("beginner", "step-by-step with examples", "")
    )
    weak_set = {
        _clean_topic_phrase(w)
        for w in (cur_weak or "").split(",")
        if _clean_topic_phrase(w)
    }
    weak_set.update(weak_candidates)
    con.execute(
        "UPDATE student_profile SET level = ?, style = ?, weak_topics = ?,"
        " updated_at = ? WHERE user_id = ?",
        (
            level or cur_lvl,
            style or cur_style,
            ", ".join(sorted(weak_set)),
            datetime.now().isoformat(),
            ZEP_USER_ID,
        ),
    )


def get_learner_profile():
  with db() as con:
    row = con.execute(
        "SELECT level, style, weak_topics FROM student_profile WHERE user_id = ?",
        (ZEP_USER_ID,),
    ).fetchone()
  return row or ("beginner", "step-by-step with examples", "")


def _push_to_zep(chat_id, role, content, api_key):
  headers = {
      "Authorization": f"Api-Key {api_key}",
      "Content-Type": "application/json",
  }
  try:
    requests.post(
        f"{ZEP_API_URL}/users",
        headers=headers,
        json={"user_id": ZEP_USER_ID},
        timeout=5,
    )
    requests.post(
        f"{ZEP_API_URL}/threads",
        headers=headers,
        json={"thread_id": chat_id, "user_id": ZEP_USER_ID},
        timeout=5,
    )
    requests.post(
        f"{ZEP_API_URL}/threads/{chat_id}/messages",
        headers=headers,
        json={"messages": [{"role": role, "content": content}]},
        timeout=5,
    )
  except Exception:
    pass


def zep_sync_message_bg(chat_id, role, content):
  api_key = os.getenv("ZEP_API_KEY", "").strip()
  if not api_key or not content:
    return
  threading.Thread(
      target=_push_to_zep,
      args=(chat_id, role, content, api_key),
      daemon=True,
  ).start()


def create_chat():
  cid = uuid.uuid4().hex
  now = datetime.now().isoformat()
  with db() as con:
    con.execute(
        "INSERT INTO chats(id, title, created_at, updated_at) VALUES (?,"
        " 'New Chat', ?, ?)",
        (cid, now, now),
    )
  return cid


def get_chats():
  with db() as con:
    return con.execute(
        "SELECT c.id, c.title, c.updated_at FROM chats AS c WHERE EXISTS"
        " (SELECT 1 FROM messages AS m WHERE m.chat_id = c.id AND m.role ="
        " 'user') ORDER BY c.updated_at DESC"
    ).fetchall()


def get_messages(chat_id):
  with db() as con:
    return con.execute(
        "SELECT id, role, content FROM messages WHERE chat_id = ? ORDER BY id",
        (chat_id,),
    ).fetchall()


def save_message(chat_id, role, content):
  now = datetime.now().isoformat()
  with db() as con:
    cur = con.execute(
        "INSERT INTO messages(chat_id, role, content, created_at) VALUES (?,"
        " ?, ?, ?)",
        (chat_id, role, content, now),
    )
    con.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
    mid = cur.lastrowid
  zep_sync_message_bg(chat_id, role, content)
  return mid


def update_chat_title(chat_id, prompt):
  title = make_chat_title(prompt)
  with db() as con:
    if (
        con.execute(
            "SELECT COUNT(*) FROM messages WHERE chat_id = ? AND role = 'user'",
            (chat_id,),
        ).fetchone()[0]
        == 0
    ):
      con.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))


def get_memories():
  with db() as con:
    return con.execute(
        "SELECT id, content, category FROM memories ORDER BY id DESC"
    ).fetchall()


def save_memory(content, category="background", source_chat_id=None):
  content = (content or "").strip()
  category = (category or "background").strip() or "background"
  if not content:
    return
  with db() as con:
    con.execute(
        "INSERT OR IGNORE INTO memories(content, created_at, category,"
        " source_chat_id) VALUES (?, ?, ?, ?)",
        (content, datetime.now().isoformat(), category, source_chat_id),
    )
  update_learner_profile_bg(content)


def _tokens(text):
  return {t for t in re.findall(r"[a-z0-9_]+", (text or "").lower()) if len(t) > 2}


def rank_memories_background(prompt, all_memories):
  if not all_memories:
    return []
  try:
    base = select_relevant_memories(prompt, all_memories) or []
  except Exception:
    base = all_memories

  by_id, order = {}, []
  for idx, m in enumerate(base):
    mid = int(m[0])
    by_id[mid] = m
    order.append((mid, idx))
  for m in all_memories:
    mid = int(m[0])
    if mid not in by_id:
      by_id[mid] = m
      order.append((mid, len(base) + 5))

  with db() as con:
    usage = {
        int(r[0]): (int(r[1] or 0), int(r[2] or 0), int(r[3] or 0))
        for r in con.execute(
            "SELECT memory_id, use_count, helpful_count, unhelpful_count FROM"
            " memory_usage"
        ).fetchall()
    }

  q_tok = _tokens(prompt)
  scored = []
  for mid, b_idx in order:
    _, content, cat = by_id[mid]
    overlap = len(q_tok & _tokens(f"{cat} {content}"))
    uses, up, down = usage.get(mid, (0, 0, 0))
    net = up - down
    score = (
        max(0.0, 5.0 - b_idx * 0.35)
        + overlap * 1.25
        + net * 1.1
        - max(0, down - up) * 0.75
        + min(uses * 0.1, 1.0)
    )
    scored.append((score, mid, by_id[mid]))

  scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
  return [x[2] for x in scored]


def record_retrieval_background(message_id, memory_ids, chat_id):
  if not memory_ids:
    return
  now = datetime.now().isoformat()
  with db() as con:
    for mid in {int(m) for m in memory_ids}:
      con.execute(
          "INSERT INTO memory_usage(memory_id, use_count, helpful_count,"
          " unhelpful_count, last_used_at, last_chat_id) VALUES (?, 1, 0, 0,"
          " ?, ?) ON CONFLICT(memory_id) DO UPDATE SET use_count ="
          " memory_usage.use_count + 1, last_used_at = excluded.last_used_at,"
          " last_chat_id = excluded.last_chat_id",
          (mid, now, chat_id),
      )
      if message_id:
        con.execute(
            "INSERT OR IGNORE INTO message_memories(message_id, memory_id)"
            " VALUES (?, ?)",
            (int(message_id), mid),
        )


def sync_feedback_background(message_id, chat_id, rating):
  rating = int(rating)
  now = datetime.now().isoformat()
  with db() as con:
    prev = con.execute(
        "SELECT rating FROM feedback WHERE message_id = ?", (int(message_id),)
    ).fetchone()
    prev_rating = int(prev[0]) if prev is not None else None
    con.execute(
        "INSERT INTO feedback(message_id, chat_id, rating, created_at) VALUES"
        " (?, ?, ?, ?) ON CONFLICT(message_id) DO UPDATE SET rating ="
        " excluded.rating, created_at = excluded.created_at",
        (int(message_id), chat_id, rating, now),
    )
    if prev_rating != rating:
      mids = [
          r[0]
          for r in con.execute(
              "SELECT memory_id FROM message_memories WHERE message_id = ?",
              (int(message_id),),
          ).fetchall()
      ]
      if not mids and chat_id:
        mids = [
            r[0]
            for r in con.execute(
                "SELECT memory_id FROM memory_usage WHERE last_chat_id = ?"
                " ORDER BY last_used_at DESC LIMIT 5",
                (chat_id,),
            ).fetchall()
        ]
      col = "helpful_count" if rating == 1 else "unhelpful_count"
      for mid in mids:
        con.execute(
            f"INSERT INTO memory_usage(memory_id, use_count, helpful_count,"
            f" unhelpful_count, last_used_at, last_chat_id) VALUES (?, 0, ?,"
            f" ?, ?, ?) ON CONFLICT(memory_id) DO UPDATE SET {col} ="
            f" memory_usage.{col} + 1",
            (
                int(mid),
                1 if rating == 1 else 0,
                1 if rating == 0 else 0,
                now,
                chat_id,
            ),
        )
    record_evaluation_snapshot_bg(con, chat_id=chat_id)


def ask_mentor(memories, history, thinking, provider="Ollama (Local)"):
  lvl, style, weak = get_learner_profile()
  profile_line = (
      f"[student_profile] level={lvl}; style={style};"
      f" difficult_topics={weak or 'none'}"
  )
  mem_lines = [profile_line] + [
      f"[{cat}] {content}" for _, content, cat in (memories or [])
  ]
  messages = [{"role": "system", "content": build_mentor_prompt(mem_lines)}]
  messages.extend(
      {"role": role, "content": content}
      for _, role, content in (history or [])
      if role in ("user", "assistant")
  )

  if provider == "Groq (Fast Cloud)":
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
      raise RuntimeError(
          "GROQ_API_KEY set nahi hai. Environment variable set karo ya Ollama"
          " select karo."
      )
    resp = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={"model": GROQ_MODEL, "messages": messages, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    content = (
        resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
    )
    return content, ""

  sync_learning_engine_config()
  resp = requests.post(
      OLLAMA_URL,
      json={
          "model": OLLAMA_MODEL,
          "messages": messages,
          "stream": False,
          "think": thinking,
      },
      timeout=300,
  )
  resp.raise_for_status()
  msg = resp.json().get("message", {})
  return msg.get("content", ""), msg.get("thinking", "")


setup_db()
sync_learning_engine_config()
if "current_chat_id" not in st.session_state:
  st.session_state.current_chat_id = create_chat()

with st.sidebar:
  st.markdown("## 🧠 AI Mentor")
  if st.button("＋  New Chat", use_container_width=True):
    st.session_state.current_chat_id = create_chat()
    st.rerun()

  st.divider()
  st.caption("YOUR CHATS")
  for cid, title, _ in get_chats():
    if st.button(
        title or "New Chat",
        key=f"open_chat_{cid}",
        use_container_width=True,
        type=(
            "primary" if cid == st.session_state.current_chat_id else "secondary"
        ),
    ):
      st.session_state.current_chat_id = cid
      st.rerun()

  st.divider()
  provider = st.selectbox(
      "Engine", ["Ollama (Local)", "Groq (Fast Cloud)"], key="engine_choice"
  )
  st.caption(
      f"MODEL · {GROQ_MODEL if provider == 'Groq (Fast Cloud)' else OLLAMA_MODEL}"
  )

header_col, setting_col = st.columns([5, 1])
with header_col:
  st.markdown('<div class="main-title">AI Mentor</div>', unsafe_allow_html=True)
  st.markdown(
      '<div class="subtitle">Your personal local AI assistant</div>',
      unsafe_allow_html=True,
  )
with setting_col:
  thinking = st.toggle("Thinking", value=True)

st.divider()

current_chat_id = st.session_state.current_chat_id
current_messages = get_messages(current_chat_id)

if not current_messages:
  st.markdown(
      "<br><br><h2 style='text-align:center;color:#eeeeee;'>What can I help"
      " you with?</h2><p style='text-align:center;color:#999999;'>Ask"
      " questions, learn new things, solve problems or discuss your"
      " ideas.</p>",
      unsafe_allow_html=True,
  )

for msg_id, role, content in current_messages:
  with st.chat_message(role):
    st.markdown(content)
    if role == "assistant":
      rating = st.feedback("thumbs", key=f"feedback_{msg_id}")
      if rating is not None:
        sync_feedback_background(msg_id, current_chat_id, rating)

prompt = st.chat_input("Message your AI Mentor...")
if prompt:
  with st.chat_message("user"):
    st.markdown(prompt)

  update_chat_title(current_chat_id, prompt)
  update_learner_profile_bg(prompt)
  save_message(current_chat_id, "user", prompt)

  if prompt.lower().startswith("remember this:"):
    fact = prompt.split(":", 1)[1].strip()
    answer = (
        "I've saved that information in local memory."
        if fact
        else "Please write something after 'Remember this:'."
    )
    if fact:
      save_memory(fact, "background", current_chat_id)
    assistant_id = save_message(current_chat_id, "assistant", answer)
    with st.chat_message("assistant"):
      st.markdown(answer)
      rating = st.feedback("thumbs", key=f"feedback_{assistant_id}")
      if rating is not None:
        sync_feedback_background(assistant_id, current_chat_id, rating)
  else:
    with st.chat_message("assistant"):
      try:
        sync_learning_engine_config()
        for item in extract_memories(prompt) or []:
          save_memory(item["content"], item["category"], current_chat_id)

        relevant = rank_memories_background(prompt, get_memories())
        used_ids = [int(m[0]) for m in relevant]
        history = get_messages(current_chat_id)

        with st.spinner("Mentor is thinking..."):
          answer, thought = ask_mentor(
              relevant, history, thinking, provider=provider
          )

        if not answer.strip():
          answer = "I couldn't generate a response. Please try again."

        st.markdown(answer)
        if thought and thinking and provider == "Ollama (Local)":
          with st.expander("Model thinking output"):
            st.markdown(thought)

        assistant_id = save_message(current_chat_id, "assistant", answer)
        record_retrieval_background(assistant_id, used_ids, current_chat_id)

        rating = st.feedback("thumbs", key=f"feedback_{assistant_id}")
        if rating is not None:
          sync_feedback_background(assistant_id, current_chat_id, rating)

      except requests.exceptions.ConnectionError:
        st.error(
            "Connection failed. Make sure Ollama is running or check your"
            " network/API settings."
        )
      except requests.exceptions.Timeout:
        st.error("AI response timed out. Please try again.")
      except requests.exceptions.HTTPError as e:
        st.error(f"API error: {e}")
      except Exception as e:
        st.error(f"AI Error: {e}")