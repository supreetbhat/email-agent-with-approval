# Email agent with login and approval

An email assistant with two safety steps. You must log in before it can open the inbox, and you must approve every email before it is sent.

I learned to build this in LangChain Academy's [LangChain Foundations](https://github.com/langchain-ai/lca-lc-foundations) course, where I did it as the project on human approval. The design and most of the code are from the course.

## How it works

```mermaid
flowchart LR
    start[Start] --> login{Logged in?}
    login -- no --> auth[Only the login tool]
    auth --> login
    login -- yes --> tools[Read inbox, write email]
    tools --> approve{You approve?}
    approve -- yes --> sent[Email sent]
    approve -- no --> tools
```

- **Before login**, the model sees only the login tool and a prompt about logging in.
- **After login**, it gets the inbox and send tools and a new prompt.
- **Before sending**, the agent stops and waits. You can approve, edit or reject the email.

## What is different from the course version

- **A closed gap:** in the course version the mail tools are only hidden before login, so a direct call to one still worked. Here the call is refused in code, and a test covers it.
- It uses Gemini instead of OpenAI.
- It has tests that need no API key.

## Run it

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and a [Google AI Studio](https://aistudio.google.com/apikey) key.

```bash
git clone https://github.com/supreetbhat/email-agent-with-approval.git
cd email-agent-with-approval
uv sync
cp .env.example .env   # then add your key
```

```bash
uv run langgraph dev
```

This opens the agent in LangGraph Studio. You can also chat with it at [agentchat.vercel.app](https://agentchat.vercel.app), using `http://localhost:2024` as the address and `agent` as the assistant ID.

The demo login is `julie@example.com` with the password `password123`.

## Tests

```bash
uv run pytest
```

## Limits

This is a demo. The inbox holds one sample email, "sending" only returns a message, and the login is a fixed example. A real version would need a mail service and proper sign-in, and the password should never pass through the model.

## Credits

Based on the [course code](https://github.com/langchain-ai/lca-lc-foundations) by LangChain (MIT licence).
