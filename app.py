import json
import logging

import streamlit as st
from zep_cloud.client import Zep

import memory_ops
from agent import ZepConversableAgent
from auth import Account, AuthError, AuthStore
from config import SETTINGS
from llm_config import build_config_list
from prompt import agent_system_message
from team import Team

logging.basicConfig(level=logging.INFO)

WELCOME_MESSAGE = "Welcome! 😊 How can I assist you today?"

SESSION_KEYS = (
    "account",
    "zep_session_id",
    "zep_user_id",
    "full_name",
    "chat_initialized",
    "messages",
    "agent",
    "model",
    "model_choice",  # widget key of the model dropdown, must not outlive the session
    "facts",
)


# ----------------------------------------------------------------- helpers
@st.cache_resource
def get_auth_store(path: str) -> AuthStore:
    return AuthStore(path)


def flash(kind: str, text: str) -> None:
    """Show a message after the next rerun."""
    st.session_state["_flash"] = (kind, text)


def show_flash() -> None:
    item = st.session_state.pop("_flash", None)
    if item:
        getattr(st, item[0])(item[1])


def reset_session() -> None:
    for key in SESSION_KEYS:
        st.session_state.pop(key, None)


@st.cache_data(ttl=30, show_spinner=False)
def installed_models(host: str) -> list[str]:
    """Models pulled in Ollama (empty list if Ollama is unreachable)."""
    try:
        import ollama

        return sorted(m.model for m in ollama.Client(host=host).list().models)
    except Exception:
        return []


def build_agent(session_id: str, model: str) -> ZepConversableAgent:
    return ZepConversableAgent(
        name="ZEP AGENT",
        system_message=agent_system_message,
        llm_config={"config_list": build_config_list(model, SETTINGS.ollama_host)},
        zep_session_id=session_id,
        zep_client=st.session_state.zep,
        min_fact_rating=SETTINGS.min_fact_rating,
        function_map=None,
        human_input_mode="NEVER",
    )


def format_event(event: dict) -> str:
    if event["type"] == "tool":
        args = json.dumps(event["args"], ensure_ascii=False)
        result = " ".join(str(event["result"]).split())
        if len(result) > 240:
            result = result[:240] + "…"
        return f"🔧 `{event['name']}({args})` → {result}"
    if event["type"] == "warn":
        return f"⚠️ {event['text']}"
    return f"**{event['agent']}** · {event['text']}"


# ---------------------------------------------------------------- sessions
def initialize_zep_client(api_key: str) -> bool:
    try:
        st.session_state.zep = Zep(api_key=api_key)
        st.session_state.zep_api_key = api_key
        reset_session()  # new key -> old session is invalid
        return True
    except Exception as e:
        st.session_state.zep = None
        st.error(f"Failed to initialize Zep client: {e}")
        return False


def initialize_session(account: Account) -> None:
    zep = st.session_state.get("zep")
    if zep is None:
        st.error("Zep client not initialized.")
        return

    reset_session()
    try:
        session_id, existed = memory_ops.start(
            zep, account.user_id, account.first_name, account.last_name
        )
    except Exception as e:
        st.error(f"Failed to initialize Zep user/session: {e}")
        return

    model = SETTINGS.default_model
    st.session_state.update(
        account=account,
        zep_session_id=session_id,
        zep_user_id=account.user_id,
        full_name=account.full_name,
        agent=build_agent(session_id, model),
        model=model,
        facts=None,
        messages=[{"role": "assistant", "content": WELCOME_MESSAGE}],
        chat_initialized=True,
    )
    flash("success", f"{'Welcome back' if existed else 'Welcome'}, {account.first_name}!")
    st.rerun()


def start_new_session() -> None:
    """New conversation for the same user (long-term memory is kept). Button callback."""
    try:
        session_id = memory_ops.open_session(st.session_state.zep, st.session_state.zep_user_id)
    except Exception as e:
        flash("error", f"Could not start a new session: {e}")
        return
    st.session_state.update(
        zep_session_id=session_id,
        agent=build_agent(session_id, st.session_state.model),
        messages=[{"role": "assistant", "content": WELCOME_MESSAGE}],
    )
    flash("success", "New conversation started. I still remember you.")


def switch_model() -> None:
    """Selectbox callback: rebuild the agent for the chosen model."""
    choice = st.session_state.model_choice
    st.session_state.update(
        model=choice, agent=build_agent(st.session_state.zep_session_id, choice)
    )


def logout() -> None:
    """Button callback."""
    reset_session()
    flash("info", "Logged out.")


def forget_me() -> None:
    """Button callback: delete this person's memory in Zep AND their account."""
    account: Account = st.session_state.account
    try:
        memory_ops.forget_user(st.session_state.zep, st.session_state.zep_user_id)
    except Exception as e:
        flash("error", f"Could not delete memory: {e}")
        return
    get_auth_store(SETTINGS.auth_db).delete(account.username)
    reset_session()
    flash("success", "Your memory and your account were deleted.")


def delete_fact(fact_uuid: str) -> None:
    """Button callback: remove one stored fact."""
    try:
        memory_ops.delete_fact(st.session_state.zep, fact_uuid)
        st.session_state.facts = [
            f for f in (st.session_state.facts or []) if f.uuid_ != fact_uuid
        ]
    except Exception as e:
        flash("error", f"Could not delete: {e}")


# ------------------------------------------------------------- conversation
def recent_history() -> list[dict]:
    turns = SETTINGS.history_turns * 2
    msgs = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m["content"] != WELCOME_MESSAGE
    ]
    return msgs[-turns:] if turns > 0 else []


def handle_conversation(prompt: str, use_tools: bool) -> None:
    agent = st.session_state.agent
    model = st.session_state.model
    team = Team(agent, SETTINGS.ollama_host, model, use_tools, SETTINGS.max_tool_steps)

    history = recent_history()  # before adding the new prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    agent.last_zep_error = None
    agent._zep_persist_user_message(prompt, user_name=st.session_state.full_name.upper())
    agent._zep_fetch_and_update_system_message()

    activity: list[str] = []
    with st.chat_message("assistant"):
        activity_box = st.container()
        placeholder = st.empty()
        placeholder.markdown("Thinking...")
        status = None
        reply = ""
        try:
            for event in team.run(prompt, history):
                if event["type"] == "token":
                    reply = event["text"]
                    if reply:
                        placeholder.markdown(reply + " ▌")
                    continue
                line = format_event(event)
                activity.append(line)
                with activity_box:
                    if status is None:
                        status = st.status("🤝 Agent team at work", expanded=True)
                status.write(line)
        except Exception as e:
            placeholder.error(
                f"Could not get a response. Is Ollama running and `{model}` pulled? ({e})"
            )
            return
        if status is not None:
            status.update(label="🤝 Agent team done", state="complete", expanded=False)

        reply = reply.strip() or "Sorry, I couldn't generate a response."
        placeholder.markdown(reply)
        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "activity": activity}
        )
        st.session_state.facts = None  # memory may have changed, reload on next open

    if agent.last_zep_error:
        st.warning(agent.last_zep_error)


# ----------------------------------------------------------------- sidebar
def render_memory_panel() -> None:
    with st.expander("🧠 What I remember about you"):
        if st.button("Load / refresh memories", use_container_width=True):
            try:
                st.session_state.facts = memory_ops.list_facts(
                    st.session_state.zep, st.session_state.zep_user_id
                )
            except Exception as e:
                st.error(f"Could not load memories: {e}")

        facts = st.session_state.get("facts")
        if facts is None:
            st.caption("Click the button to load. New facts can take a few seconds to appear.")
        elif not facts:
            st.caption("Nothing stored yet. Chat a bit and check again.")
        else:
            for fact in facts:
                rating = f" · ⭐ {fact.rating:.2f}" if fact.rating is not None else ""
                st.markdown(f"- {fact.fact}{rating}")
                st.button("Delete", key=f"del_{fact.uuid_}", on_click=delete_fact,
                          args=(fact.uuid_,))


def transcript() -> str:
    lines = [f"# Chat with {st.session_state.full_name}\n"]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else "Assistant"
        lines.append(f"**{who}:** {m['content']}\n")
    return "\n".join(lines)


def render_chat_controls() -> bool:
    """Controls shown once a session is active. Returns the 'use tools' flag."""
    st.divider()
    st.subheader(f"👤 {st.session_state.full_name}")
    st.caption(f"@{st.session_state.account.username} · session {st.session_state.zep_session_id[:8]}")

    options = installed_models(SETTINGS.ollama_host)
    current = st.session_state.model
    if current not in options:
        options = [current] + options
        if len(options) == 1:
            st.caption("⚠️ Could not reach Ollama to list models.")
    st.selectbox("Model", options, index=options.index(current), key="model_choice",
                 on_change=switch_model)

    use_tools = st.toggle(
        "Use tools (web search, calculator)",
        value=True,
        help="A Planner decides when needed. Web searches send your query to the internet.",
    )

    render_memory_panel()

    st.button("🆕 New conversation", use_container_width=True, on_click=start_new_session)
    st.download_button(
        "⬇️ Export chat",
        data=transcript(),
        file_name="chat.md",
        mime="text/markdown",
        use_container_width=True,
    )
    st.button("Log out", use_container_width=True, on_click=logout)

    with st.expander("⚠️ Danger zone"):
        st.caption("Deletes ALL your memory from Zep and your account. This cannot be undone.")
        confirm = st.checkbox("Yes, delete everything about me")
        st.button("🗑️ Forget me", disabled=not confirm, type="primary", on_click=forget_me)
    return use_tools


def render_auth_forms() -> None:
    store = get_auth_store(SETTINGS.auth_db)
    login_tab, register_tab = st.tabs(["Log in", "Register"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Log in")
        if submitted:
            try:
                initialize_session(store.login(username, password))
            except AuthError as e:
                st.error(str(e))

    with register_tab:
        with st.form("register_form"):
            username = st.text_input("Choose a username", key="reg_username")
            first = st.text_input("First name", key="reg_first")
            last = st.text_input("Last name", key="reg_last")
            password = st.text_input("Password (8+ characters)", type="password", key="reg_password")
            confirm = st.text_input("Repeat password", type="password", key="reg_confirm")
            submitted = st.form_submit_button("Create account")
        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    initialize_session(store.register(username, password, first, last))
                except AuthError as e:
                    st.error(str(e))


def render_sidebar() -> bool:
    use_tools = True
    with st.sidebar:
        st.header("🧠 Zep Memory Agent")

        if SETTINGS.zep_api_key:  # server-side key: one key for every user
            if st.session_state.get("zep") is None:
                initialize_zep_client(SETTINGS.zep_api_key)
        else:
            st.markdown("[Get your Zep API key](https://www.getzep.com/)")
            api_key = st.text_input(
                "Zep API Key",
                type="password",
                help="Required for memory. Or set ZEP_API_KEY on the server.",
            ).strip()
            if not api_key:
                st.warning("Please enter your Zep API key to continue!")
                return use_tools
            if api_key != st.session_state.get("zep_api_key"):
                if not initialize_zep_client(api_key):
                    return use_tools

        if st.session_state.get("zep") is None:
            return use_tools

        if st.session_state.get("chat_initialized"):
            use_tools = render_chat_controls()
        else:
            render_auth_forms()
    return use_tools


# -------------------------------------------------------------------- main
def main() -> None:
    st.set_page_config(
        page_title="Zep Memory Agent",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    col1, col2 = st.columns([5, 1])
    with col1:
        st.title("🧠 Zep Memory Agent")
        st.caption("Zep memory · AG2 · local Ollama models · agent team with tools")
    with col2:
        if st.button("Clear ↺") and st.session_state.get("chat_initialized"):
            st.session_state.messages = []
            st.session_state.agent.clear_history()
            st.rerun()

    show_flash()
    use_tools = render_sidebar()

    if not st.session_state.get("chat_initialized"):
        if st.session_state.get("zep") is not None:
            st.info("Log in or register in the sidebar to start chatting 💬")
        return

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message.get("activity"):
                with st.expander("🤝 Agent activity"):
                    for line in message["activity"]:
                        st.markdown(line)
            st.markdown(message["content"])

    if prompt := st.chat_input("Type your message..."):
        handle_conversation(prompt, use_tools)


if __name__ == "__main__":
    main()
