"""Opt-in literal intent search for deferred tools."""

import pytest
from langchain_core.tools import StructuredTool

from deerflow.tools.builtins.tool_search import DeferredToolCatalog, build_tool_search_tool


def make_tool(name, description="A deferred tool."):
    return StructuredTool.from_function(lambda query="": query, name=name, description=description)


@pytest.mark.parametrize("query", ["keywords:notebook jupyter", "keywords:JUPYTER notebook", "keywords: notebook\tJupyter notebook "])
def test_keywords_find_reordered_notebook_intent(query):
    notebook = make_tool("jupyter_notebook", "Create and edit notebooks in Jupyter")
    catalog = DeferredToolCatalog((make_tool("unrelated"), notebook))
    assert catalog.search(query) == [notebook]


def test_keywords_rank_coverage_then_name_hits_with_stable_ties():
    partial = make_tool("notebook")
    description = make_tool("editor", "Jupyter notebook")
    mixed = make_tool("jupyter", "Edit a notebook")
    first = make_tool("jupyter_notebook")
    second = make_tool("notebook_jupyter")
    catalog = DeferredToolCatalog((partial, description, mixed, first, second))
    expected = [first, second, mixed, description, partial]
    assert catalog.search("keywords:notebook jupyter") == expected
    assert catalog.search("keywords:jupyter notebook") == expected
    assert catalog.search("keywords:jupyter jupyter notebook") == expected


def test_keywords_question_words_cannot_push_a_subject_match_out_of_the_top_five() -> None:
    target = make_tool("get_new_users", "Count new users for a game on a given date.")
    distractors = tuple(make_tool(f"list_{topic}", f"Show the status of {topic} in a project that is active.") for topic in ("orders", "tasks", "tickets", "rooms", "events"))
    catalog = DeferredToolCatalog((*distractors, target))

    assert catalog.search("keywords:new users game") == [target]
    assert catalog.search("keywords:what is the number of new users in the game") == [target, *distractors[:4]]


@pytest.mark.parametrize(
    ("query", "whole", "infix"),
    [
        ("user", "get_user", "superuser"),
        ("log", "audit.log", "catalog"),
        ("is", "is-available", "list"),
        ("sign in", "sign_in", "sign_invoice"),
        ("repo.add", "repo.add", "repo.add-v2"),
    ],
)
def test_keywords_prefer_name_parts_without_losing_literal_substrings(query: str, whole: str, infix: str) -> None:
    partial = make_tool(infix)
    exact = make_tool(whole)
    catalog = DeferredToolCatalog((partial, exact))
    assert catalog.search(f"keywords:{query}") == [exact, partial]


@pytest.mark.parametrize(
    ("query", "verb", "name", "description", "records"),
    [
        ("log in", "log", "login", "Authenticate to the service.", "Read records."),
        ("sign in", "sign", "signIn", "Start a session.", "Read records."),
        ("check in", "check", "checkin", "Register a hotel guest.", "Read records."),
        ("log in", "log", "authenticate", "Log in to the service.", "Read records."),
        ("log in", "log", "login", "Authenticate to the service.", "Read records in a file."),
        ("log in github", "log", "login", "Authenticate to GitHub.", "Read GitHub records."),
        ("how do I log in", "log", "login", "Authenticate to the service.", "Read records."),
        ("how to log in", "log", "authenticate", "Log in to the service.", "Read records."),
    ],
)
def test_keywords_keep_verb_particles_in_phrase_coverage(query: str, verb: str, name: str, description: str, records: str) -> None:
    target = make_tool(name, description)
    distractors = tuple(make_tool(f"{topic}_{verb}", records) for topic in ("audit", "error", "access", "debug", "server"))
    catalog = DeferredToolCatalog((*distractors, target))

    assert catalog.search(f"keywords:{query}") == [target, *distractors[:4]]


@pytest.mark.parametrize("query", ["how do I log in with a password", "how do I log in from the browser"])
def test_keywords_preserve_descriptive_phrase_matches_in_questions(query: str) -> None:
    target = make_tool("authenticate", "Log in to the service.")
    logs = tuple(make_tool(f"audit_log_{i}", "Read records.") for i in range(5))
    catalog = DeferredToolCatalog((*logs, target))
    assert catalog.search(f"keywords:{query}") == [target, *logs[:4]]


@pytest.mark.parametrize(
    ("query", "verb"),
    [
        ("how do I log in with a password", "log"),
        ("how do I log in from the browser", "log"),
        ("how do I check in for a flight", "check"),
    ],
)
def test_keywords_recognize_compound_names_in_questions(query: str, verb: str) -> None:
    target = make_tool(f"{verb}in", "Start a session.")
    distractors = tuple(make_tool(f"audit_{verb}_{i}", "Read records.") for i in range(5))
    catalog = DeferredToolCatalog((*distractors, target))
    assert catalog.search(f"keywords:{query}") == [target, *distractors[:4]]


@pytest.mark.parametrize(("verb", "target_name"), [("check", "checkIn"), ("log", "login"), ("sign", "service_signin")])
def test_keywords_recognize_compound_name_parts_in_either_query_order(verb: str, target_name: str) -> None:
    target = make_tool(target_name)
    partial = tuple(make_tool(f"{verb}_{topic}") for topic in ("inventory", "invoice", "installation", "instance", "integrity"))
    catalog = DeferredToolCatalog((*partial, target))

    assert catalog.search(f"keywords:{verb} in") == [target, *partial[:4]]
    assert catalog.search(f"keywords:in {verb}") == [target, *partial[:4]]


def test_keywords_question_words_do_not_outweigh_a_whole_name_part() -> None:
    target = make_tool("get_id", "Fetch an identifier.")
    partial = make_tool("list_videos", "Read the video records.")
    catalog = DeferredToolCatalog((partial, target))

    assert catalog.search("keywords:what is the id") == [target, partial]


def test_keywords_prefer_content_name_hits_to_question_words() -> None:
    named = make_tool("weather", "City forecast")
    incidental = make_tool("list_reports", "What is the weather forecast in a city?")
    fallback = make_tool("list_meetings", "Who is in the room?")
    catalog = DeferredToolCatalog((incidental, fallback, named))
    assert catalog.search("keywords:what is the weather forecast in a city") == [named, incidental, fallback]


@pytest.mark.parametrize("query", ["keywords:", "keywords:   ", "keywords:unmatched"])
def test_keywords_empty_and_unmatched_return_empty(query):
    assert DeferredToolCatalog((make_tool("jupyter_notebook"),)).search(query) == []


def test_keywords_treat_regex_metacharacters_literally():
    literal = make_tool("literal", "Use a+b and [draft]")
    other = make_tool("aaab", "draft")
    catalog = DeferredToolCatalog((other, literal))
    assert catalog.search("keywords:a+b [draft]") == [literal]
    assert catalog.search("keywords:.*") == []
    assert catalog.search("a+b") == [other]
    assert DeferredToolCatalog((make_tool("repo_add"),)).search("keywords:repo.add") == []


def test_keywords_casefold_unicode():
    tool = make_tool("strasse", "笔记本")
    assert DeferredToolCatalog((tool,)).search("keywords:STRAẞE 笔记本") == [tool]


def test_keywords_cap_preserves_catalog_order():
    tools = tuple(make_tool(f"notebook_{i}") for i in range(8))
    catalog = DeferredToolCatalog(tools)
    assert catalog.search("keywords:notebook") == list(tools[:5])
    assert catalog.search("select:" + ",".join(t.name for t in tools)) == list(tools)
    assert catalog.search("select:NOTEBOOK_0") == []


def test_keywords_bound_query_characters_and_unique_terms():
    target = make_tool("target")
    catalog = DeferredToolCatalog((target,))
    assert catalog.search("keywords:" + "x" * 256 + " target") == []
    assert catalog.search("keywords:" + " ".join(f"x{i}" for i in range(16)) + " target") == []
    assert catalog.search("keywords:" + "x " * 16 + "target") == [target]


def test_keywords_do_not_change_legacy_required_name_or_regex():
    tool = make_tool("jupyter_notebook", "Create and edit notebooks in Jupyter")
    catalog = DeferredToolCatalog((tool,))
    assert catalog.search("notebook jupyter") == []
    assert catalog.search("jupyter.*notebook") == [tool]
    assert catalog.search("+jupyter notebook") == [tool]


def test_keywords_promote_full_schema_through_tool_call():
    notebook = make_tool("jupyter_notebook", "Create and edit notebooks in Jupyter")
    catalog = DeferredToolCatalog((notebook,))
    search = build_tool_search_tool(catalog)
    result = search.invoke({"type": "tool_call", "id": "keyword-call", "name": "tool_search", "args": {"query": "keywords:notebook jupyter"}})
    assert result.update["promoted"] == {"catalog_hash": catalog.hash, "names": [notebook.name]}
    assert '"name": "jupyter_notebook"' in result.update["messages"][0].content
