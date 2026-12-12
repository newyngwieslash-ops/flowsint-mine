import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_current_user
from app.main import app
from flowsint_core.core.models import (
    Analysis,
    Base,
    Chat,
    Investigation,
    InvestigationUserRole,
    Profile,
    Sketch,
)
from flowsint_core.core.postgre_db import get_db
from flowsint_core.core.services import canvas_agent
from flowsint_core.core.services.chat_service import ChatService
from flowsint_core.core.types import Role


def tool(name, arguments="{}"):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "abc123def",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


@pytest.fixture
def scene(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'agent.db').as_posix()}")
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine, expire_on_commit=False)
    with sessions.begin() as db:
        owner = Profile(id=uuid4(), email="owner@example.org", hashed_password="test")
        investigation = Investigation(id=uuid4(), name="Audit", owner=owner)
        sketch = Sketch(id=uuid4(), title="Canvas", investigation=investigation)
        chat = Chat(
            id=uuid4(), title="Chat", investigation=investigation, owner_id=owner.id
        )
        role = InvestigationUserRole(
            user=owner, investigation=investigation, roles=[Role.EDITOR]
        )
        db.add_all([owner, investigation, sketch, chat, role])

    def database():
        with sessions() as db:
            yield db

    model = SimpleNamespace(tool_turn=AsyncMock())
    graph = MagicMock()
    graph.count_nodes_by_sketch.return_value = 3
    graph.count_edges_by_sketch.return_value = 2
    monkeypatch.setattr(canvas_agent, "Neo4jGraphRepository", lambda: graph)
    monkeypatch.setattr(ChatService, "get_llm_provider", lambda self, user_id: model)
    app.dependency_overrides[get_db] = database
    app.dependency_overrides[get_current_user] = lambda: owner
    client = TestClient(app)
    base = f"/api/chats/{chat.id}"
    stream = f"/api/chats/stream/{chat.id}"

    def ask(prompt="Count nodes and relationships"):
        response = client.post(
            stream, json={"prompt": prompt, "sketch_id": str(sketch.id)}
        )
        assert response.status_code == 200, response.text
        return [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]

    def preview():
        model.tool_turn.side_effect = [tool("preview_statistics_report")]
        events = ask("Save the statistics in a report")
        assert any(event["type"] == "data-report" for event in events), events
        return events[0]["messageId"]

    def decide(message_id, decision="confirm", **extra):
        return client.post(
            f"{base}/reports/{message_id}/decision",
            json={"sketch_id": str(sketch.id), "decision": decision, **extra},
        )

    yield SimpleNamespace(
        ask=ask,
        preview=preview,
        decide=decide,
        client=client,
        base=base,
        stream=stream,
        model=model,
        graph=graph,
        db=sessions,
        role=role,
        sketch=sketch,
        owner=owner,
    )
    client.close()
    app.dependency_overrides.clear()
    engine.dispose()


@pytest.mark.parametrize("nodes,edges", [(3, 2), (0, 0)])
def test_tool_receipt_returns_to_model_and_chat(scene, nodes, edges):
    scene.graph.count_nodes_by_sketch.return_value = nodes
    scene.graph.count_edges_by_sketch.return_value = edges

    async def reply(messages, tools):
        if messages[-1]["role"] != "tool":
            assert {item["function"]["name"] for item in tools} == {
                "get_canvas_statistics",
            }
            return tool("get_canvas_statistics")
        assert messages[-1]["tool_call_id"] == "abc123def"
        assert json.loads(messages[-1]["content"]) == {
            "nodes": nodes,
            "relationships": edges,
        }
        return {"role": "assistant", "content": f"{nodes} nodes, {edges} relationships"}

    scene.model.tool_turn.side_effect = reply
    events = scene.ask()
    assert any(
        item.get("delta") == f"{nodes} nodes, {edges} relationships" for item in events
    )
    scene.graph.count_nodes_by_sketch.assert_called_once_with(str(scene.sketch.id))
    scene.graph.count_edges_by_sketch.assert_called_once_with(str(scene.sketch.id))
    assert (
        scene.client.get(scene.base).json()["messages"][-1]["id"]
        == events[0]["messageId"]
    )


@pytest.mark.parametrize(
    "prompt,answer",
    [
        ("How many nodes and edges are on this canvas?", "0 nodes, 0 relationships"),
        ("What's the total here?", "0 nodes, 0 relationships"),
        ("这张画布一共有几个节点、多少条关系？", "当前画布有 0 个节点、0 条关系。"),
        ("请数一下这张画布的节点和关系，分别报数。", "当前画布有 0 个节点、0 条关系。"),
    ],
)
@pytest.mark.parametrize("calls_tool", [False, True])
def test_count_answer_is_the_current_receipt_even_if_model_guesses(
    scene, prompt, answer, calls_tool
):
    scene.graph.count_nodes_by_sketch.return_value = 0
    scene.graph.count_edges_by_sketch.return_value = 0
    guess = {"role": "assistant", "content": "7 nodes, 4 relationships"}

    async def reply(messages, tools):
        if messages[-1]["role"] != "tool":
            return tool("get_canvas_statistics") if calls_tool else guess
        assert json.loads(messages[-1]["content"]) == {"nodes": 0, "relationships": 0}
        return guess

    scene.model.tool_turn.side_effect = reply
    events = scene.ask(prompt)
    assert [event["delta"] for event in events if event["type"] == "text-delta"] == [
        answer
    ]
    saved = scene.client.get(scene.base).json()["messages"][-1]
    assert saved["content"] == answer
    assert saved["context"]["statistics"] == {"nodes": 0, "relationships": 0}
    scene.graph.count_nodes_by_sketch.assert_called_once_with(str(scene.sketch.id))


@pytest.mark.parametrize(
    "prompt",
    [
        "What relationship connects these selected nodes?",
        "这几个节点之间有什么关系？",
        "它们有什么共同点？",
        "How many of the selected nodes share an address?",
    ],
)
def test_selected_node_question_keeps_the_normal_model_answer(scene, prompt):
    async def reply(messages, tools):
        assert any("first; second" in message["content"] for message in messages)
        return tool("answer_question", '{"text":"These 2 nodes share an address."}')

    scene.model.tool_turn.side_effect = reply
    response = scene.client.post(
        scene.stream,
        json={
            "prompt": prompt,
            "sketch_id": str(scene.sketch.id),
            "context": ["first", "second"],
        },
    )
    assert "These 2 nodes share an address." in response.text
    assert "data-statistics" not in response.text
    scene.graph.count_nodes_by_sketch.assert_not_called()


@pytest.mark.parametrize(
    "prompt",
    ["Read the figures back to me", "请数一下这张画布的节点和关系，分别报数。"],
)
def test_general_answer_cannot_supply_unverified_canvas_counts(scene, prompt):
    scene.model.tool_turn.return_value = tool(
        "answer_question", '{"text":"节点有 17 个，关系有 12 条。"}'
    )
    events = scene.ask(prompt)
    answer = next(event["delta"] for event in events if event["type"] == "text-delta")
    assert "17" not in answer and "12" not in answer
    assert next(
        event["data"] for event in events if event["type"] == "data-statistics"
    ) == {"nodes": 3, "relationships": 2}
    history, _ = scene.model.tool_turn.await_args.args
    assert history[-1]["role"] == "tool"
    assert scene.model.tool_turn.await_count == 2


def test_unrequested_model_claim_about_this_canvas_gets_a_receipt(scene):
    scene.model.tool_turn.return_value = tool(
        "answer_question", json.dumps({"text": "节点有 17 个，关系有 12 条。"})
    )
    events = scene.ask("这张画布目前是什么情况？")
    assert next(
        event["data"] for event in events if event["type"] == "data-statistics"
    ) == {"nodes": 3, "relationships": 2}


@pytest.mark.parametrize("native", [True, False])
def test_ordinary_explanation_keeps_quantities_in_its_example(scene, native):
    text = "A path with 3 nodes has 2 edges."
    scene.model.tool_turn.return_value = (
        tool("answer_question", json.dumps({"text": text}))
        if native
        else {"role": "assistant", "content": text}
    )
    events = scene.ask("Explain a path in graph theory with an example")
    answer = next(event["delta"] for event in events if event["type"] == "text-delta")
    assert answer == text
    assert not any(event["type"] == "data-statistics" for event in events)
    scene.graph.count_nodes_by_sketch.assert_not_called()


@pytest.mark.parametrize(
    "prompt,context,answer",
    [
        (
            "In graph theory, can a path with 3 nodes have 2 edges?",
            [],
            "Yes. A path with 3 nodes has 2 edges.",
        ),
        (
            "图论中，3 个节点的路径可以有 2 条边吗？",
            [],
            "可以，这条路径有 3 个节点和 2 条边。",
        ),
        (
            "How many of them are nodes?",
            ["Node a", "Node b"],
            "Both are nodes, so there are 2.",
        ),
    ],
)
def test_examples_and_selection_do_not_consume_canvas_counts(
    scene, prompt, context, answer
):
    async def reply(messages, tools):
        assert [item["function"]["name"] for item in tools] == ["answer_question"]
        if messages[-1]["role"] != "tool":
            return tool("get_canvas_statistics")
        assert "nodes" not in messages[-1]["content"]
        return tool("answer_question", json.dumps({"text": answer}))

    scene.model.tool_turn.side_effect = reply
    response = scene.client.post(
        scene.stream,
        json={"prompt": prompt, "sketch_id": str(scene.sketch.id), "context": context},
    )
    assert response.status_code == 200
    saved = scene.client.get(scene.base).json()["messages"][-1]
    assert saved["content"] == answer
    assert saved["context"]["kind"] == "canvas_agent"
    assert "data-statistics" not in response.text
    scene.graph.count_nodes_by_sketch.assert_not_called()


def test_explicit_canvas_question_with_selection_uses_live_canvas(scene):
    scene.model.tool_turn.return_value = tool("answer_question", '{"text":"2"}')
    response = scene.client.post(
        scene.stream,
        json={
            "prompt": "画布有多少节点和关系？",
            "sketch_id": str(scene.sketch.id),
            "context": ["Node a", "Node b"],
        },
    )
    assert response.status_code == 200
    receipt = scene.client.get(scene.base).json()["messages"][-1]["context"]
    assert receipt["statistics"] == {"nodes": 3, "relationships": 2}


def test_confirmation_saves_the_frozen_preview_once(scene):
    message_id = scene.preview()
    draft = scene.client.get(scene.base).json()["messages"][-1]["context"]
    with scene.db() as db:
        assert db.query(Analysis).count() == 0
    scene.graph.count_nodes_by_sketch.return_value = 99
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _: scene.decide(message_id), range(2)))
    assert [response.status_code for response in responses] == [200, 200]
    assert responses[0].json()["report_id"] == responses[1].json()["report_id"]
    with scene.db() as db:
        report = db.scalars(select(Analysis)).one()
        assert report.title == draft["title"]
        assert [p["content"][0]["text"] for p in report.content["content"]] == draft[
            "body"
        ].splitlines()
        assert report.investigation_id == scene.sketch.investigation_id
    assert scene.decide(message_id, "cancel").status_code == 409


def test_follow_up_report_uses_the_measurement_shown_in_chat(scene):
    scene.model.tool_turn.side_effect = [
        tool("get_canvas_statistics"),
        {"role": "assistant", "content": "Three nodes, two relationships."},
    ]
    receipt = next(part for part in scene.ask() if part["type"] == "data-statistics")
    assert receipt["data"] == {"nodes": 3, "relationships": 2}
    scene.graph.count_nodes_by_sketch.return_value = 99
    scene.preview()
    preview = scene.client.get(scene.base).json()["messages"][-1]["context"]
    assert preview["body"] == "Nodes: 3\nRelationships: 2"
    scene.graph.count_nodes_by_sketch.assert_called_once()


def test_cancel_is_terminal_and_payload_is_server_owned(scene):
    message_id = scene.preview()
    assert scene.decide(message_id, body="Changed by client").status_code == 422
    assert scene.decide(message_id, sketch_id=str(uuid4())).status_code == 404
    assert scene.decide(message_id, "cancel").json()["status"] == "cancelled"
    assert scene.decide(message_id, "cancel").status_code == 200
    assert scene.decide(message_id).status_code == 409
    with scene.db() as db:
        assert db.query(Analysis).count() == 0


def test_permissions_checked_again_and_history_scoped(scene):
    message_id = scene.preview()
    with scene.db.begin() as db:
        db.get(InvestigationUserRole, scene.role.id).roles = [Role.VIEWER]
    assert scene.decide(message_id).status_code == 403
    with scene.db.begin() as db:
        db.delete(db.get(InvestigationUserRole, scene.role.id))
    assert scene.decide(message_id).status_code == 404
    assert scene.client.get(scene.base).status_code == 404
    assert scene.client.get("/api/chats").json() == []
    assert (
        scene.client.get(
            f"/api/chats/investigation/{scene.sketch.investigation_id}"
        ).json()
        == []
    )
    with scene.db() as db:
        assert db.query(Analysis).count() == 0


def test_foreign_canvas_and_user_refused_before_model_or_graph(scene):
    with scene.db.begin() as db:
        foreign = Investigation(id=uuid4(), name="Other")
        other_sketch = Sketch(id=uuid4(), title="Other", investigation=foreign)
        db.add_all([foreign, other_sketch])
    assert (
        scene.client.post(
            scene.stream, json={"prompt": "Count", "sketch_id": str(other_sketch.id)}
        ).status_code
        == 404
    )
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=uuid4())
    assert (
        scene.client.post(
            scene.stream, json={"prompt": "Count", "sketch_id": str(scene.sketch.id)}
        ).status_code
        == 404
    )
    scene.model.tool_turn.assert_not_called()
    scene.graph.count_nodes_by_sketch.assert_not_called()


@pytest.mark.parametrize(
    "reply", [tool("unknown"), tool("get_canvas_statistics", '{"sketch_id":"other"}')]
)
def test_invalid_tools_fail_closed(scene, reply):
    scene.model.tool_turn.return_value = reply
    assert any(event["type"] == "error" for event in scene.ask())
    scene.graph.count_nodes_by_sketch.assert_not_called()


def test_repeated_calls_and_graph_failure_stop(scene):
    scene.model.tool_turn.return_value = tool("get_canvas_statistics")
    assert any(event["type"] == "error" for event in scene.ask())
    assert scene.model.tool_turn.await_count == 4
    scene.graph.count_nodes_by_sketch.side_effect = RuntimeError(
        "private database details"
    )
    events = scene.ask()
    assert any(event["type"] == "error" for event in events)
    assert "private database details" not in str(events)


def test_ordinary_chat_keeps_streaming_with_selected_context(scene):
    async def stream(messages):
        assert any("selected node" in item.content for item in messages)
        yield "Existing reply"

    scene.model.stream = stream
    response = scene.client.post(
        scene.stream, json={"prompt": "Explain", "context": ["selected node"]}
    )
    assert response.status_code == 200 and "Existing reply" in response.text
    scene.model.tool_turn.assert_not_called()


@pytest.mark.skipif(
    not os.getenv("CANVAS_AGENT_TEST_NEO4J_URI"),
    reason="requires a disposable Neo4j test instance",
)
def test_live_graph_receipt_excludes_deleted_and_foreign_data(scene, monkeypatch):
    from neo4j import GraphDatabase

    from flowsint_core.core.graph.repository import Neo4jGraphRepository

    with GraphDatabase.driver(
        os.environ["CANVAS_AGENT_TEST_NEO4J_URI"],
        auth=("neo4j", os.environ["CANVAS_AGENT_TEST_NEO4J_PASSWORD"]),
    ) as driver:
        graph = Neo4jGraphRepository(SimpleNamespace(get_driver=lambda: driver))
        monkeypatch.setattr(canvas_agent, "Neo4jGraphRepository", lambda: graph)
        with driver.session() as session:
            session.run(
                "CREATE (first:AgentFixture {sketch_id:$sketch}), (second:AgentFixture {sketch_id:$sketch}), "
                "(gone:AgentFixture {sketch_id:$sketch,deleted_at:'test'}), (foreign:AgentFixture {sketch_id:$other}), "
                "(first)-[:LINK]->(second), (first)-[:LINK {deleted_at:'test'}]->(second), "
                "(first)-[:LINK]->(foreign), (first)-[:LINK]->(gone)",
                sketch=str(scene.sketch.id),
                other=str(uuid4()),
            ).consume()
        scene.model.tool_turn.side_effect = [
            tool("get_canvas_statistics"),
            {"role": "assistant", "content": "Statistics retrieved."},
        ]
        receipt = next(
            part for part in scene.ask() if part["type"] == "data-statistics"
        )
        assert receipt["data"] == {"nodes": 2, "relationships": 1}
