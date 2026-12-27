from agent import EmailContext, build_agent
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from scripted_model import ScriptedModel, call

LOGIN = call("authenticate", {"email": "julie@example.com", "password": "password123"}, "login")
WRONG_LOGIN = call("authenticate", {"email": "julie@example.com", "password": "nope"}, "login")
SEND = call("send_email", {"to": "jane@example.com", "subject": "Coffee", "body": "Yes!"}, "send")
CONFIG = {"configurable": {"thread_id": "1"}}


async def run(replies):
    model = ScriptedModel(replies=replies)
    agent = build_agent(model, InMemorySaver())
    result = await agent.ainvoke({"messages": [("user", "hi")]}, CONFIG, context=EmailContext())
    return model, agent, result


async def test_only_the_login_tool_is_offered_at_first():
    model, _, _ = await run([AIMessage("Please log in")])
    assert model.offered_tools == [["authenticate"]]


async def test_login_unlocks_the_mail_tools():
    model, _, _ = await run([LOGIN, AIMessage("Welcome")])
    assert model.offered_tools[-1] == ["check_inbox", "send_email"]


async def test_wrong_password_keeps_the_mail_tools_locked():
    model, _, _ = await run([WRONG_LOGIN, AIMessage("Sorry")])
    assert model.offered_tools[-1] == ["authenticate"]


async def test_sending_waits_for_approval():
    model, agent, result = await run([LOGIN, SEND, AIMessage("Sent")])
    assert "send_email" in str(result["__interrupt__"])
    assert "Email sent" not in str(result["messages"])
    approve = Command(resume={"decisions": [{"type": "approve"}]})
    result = await agent.ainvoke(approve, CONFIG, context=EmailContext())
    assert "Email sent to jane@example.com" in str(result["messages"])


async def test_rejected_email_is_not_sent():
    _, agent, _ = await run([LOGIN, SEND, AIMessage("Okay, not sent")])
    reject = Command(resume={"decisions": [{"type": "reject"}]})
    result = await agent.ainvoke(reject, CONFIG, context=EmailContext())
    assert "Email sent" not in str(result["messages"])


async def test_mail_tool_is_refused_before_login_even_if_called_directly():
    _, _, result = await run([call("check_inbox", {}), AIMessage("Please log in")])
    tool_replies = [m.text for m in result["messages"] if m.type == "tool"]
    assert tool_replies == ["Please log in first."]
