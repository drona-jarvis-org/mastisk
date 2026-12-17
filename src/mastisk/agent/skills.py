"""Procedural memory: what worked, and what did not.

A **skill** is learned when the *task* succeeds — which is not the same as every tool returning 0, and the
gap between the two is what procedural memory filled up with. "What is 2 plus 2?" was filed as the skill
`echo "2 + 2"`: exit code 0, nothing computed, the answer supplied by the model while the step took the
credit. "what is the hugging face url? ask me if you dont know" was filed as `web_search` then `ask_user`,
learned from a turn where nobody was at the keyboard to answer. Both come back later as the way to do it.

So four things are asked beyond the exit code: the answer must not be an admission of failure, a step
whose entire output was already inside the command that ran it is dropped, a step that only proved a
command exists (`which lsof`) is dropped, and `ask_user` is never part of a skill — asking is what you
do when you have no procedure, so filing it teaches the opposite of one.
Re-solving the same kind of task rehearses the skill (activation and success count go up); unused skills
fade like any other memory.

Those four are all *structural*: they read the shape of the turn, never its meaning. The skills that
got through them anyway all shared one defect no amount of shape-reading reaches — tools that ran,
succeeded, and did something other than the task. `ls -la` and `du -sh` filed as the way to "find the
largest objects in the git repository"; `open Chrome` filed for "open chrome, *search* hugging face in
it"; `which lsof` filed as the way to find which process holds a port. Every gate passed. Nothing in
the exit codes could have said otherwise, because nothing in the exit codes knows what was asked.

So two more gates, and both compare the work against the question rather than against itself:

* :func:`procedure_knew_the_answer` — deterministic. A step whose own *input* carries a specific value
  that turns up in the answer but was never in the task looked up what it had already been told.
  `research{"the macOS build number for macOS 15.1 (24B83)?"}` answering "the build is 24B83" is not a
  procedure; re-run on another Mac it returns this Mac's answer.
* :func:`judge_did_the_task` — the model, shown the task, the steps, *what the steps returned*, and
  the answer, and asked whether running those steps again is how you do this. Measured on output
  captured from the live tools, not on fixtures written by hand, because the hand-written round got
  both the score and the choice of model wrong. See the note on that function.

Both are conservative. A skill wrongly refused is relearned the next time the task comes round; a wrong
procedure filed is recalled and followed.

A **lesson** is the other half: a tool call that was really attempted and really failed. Without it the
model repeats the same wrong move every time the task comes round — it once sent a shell command to the
AppleScript tool three turns running, then told the user it was incapable of opening an app it can open.
Both live in procedural memory and both come back through :func:`skill_hints`; ``meta["failed"]`` tells
them apart, and the prompt shows lessons as things to avoid.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from mastisk.config import Config
from mastisk.llm import LLM, extract_json
from mastisk.llm.base import ToolCall
from mastisk.memory import Brain, Kind, Recall

log = logging.getLogger("mastisk.skills")

# (task, [(call, output)], answer) -> may this be filed?
Judge = Callable[[str, list[tuple["ToolCall", str]], str], bool]

_SKIP_TOOLS = {"remember", "recall", "forget"}

# Asking is the absence of a procedure, so it cannot be a step in one. It is already excluded from
# lessons for the mirror reason: nobody answering is not evidence that asking was wrong.
_NOT_A_SKILL_STEP = {"ask_user"}

# First person plus a verb of failure. Deliberately narrow — "I don't recommend sudo here" and "you
# can't use that flag" are ordinary answers and must not read as giving up.
_FAILED = (r"i(?:\s+|'m\s+|\u2019m\s+)"
           r"(?:do\s+not|don'?t|cannot|can'?t|could\s+not|couldn'?t|was\s+not\s+able|wasn'?t\s+able|"
           r"am\s+not\s+able|not\s+able|am\s+unable|was\s+unable|unable|failed)")
_GAVE_UP = re.compile(
    rf"\b{_FAILED}\s*(?:to\s+)?"
    r"(?:know|find|confirm|determine|complete|do|get|retrieve|access|open|run|answer|help|tell|have)\b"
    r"|\bno (?:results|answer|information|matches)\b"
    r"|\b(?:could not|unable to) (?:find|confirm|determine|complete|answer)\b", re.I)


def gave_up(answer: str) -> bool:
    """True when the answer itself says the task was not done.

    The one signal available locally that separates "the tools ran" from "the thing got done". The
    asymmetry runs the other way from most checks here: a false positive costs one skill that will
    be learned again next time it is used, a false negative is a wrong procedure remembered as the
    right one. So this errs towards not filing.
    """
    stripped = answer.strip()
    return not stripped or stripped == "(no answer)" or bool(_GAVE_UP.search(answer))


# Deliberately exempt: when the task *was* to print something, echoing it is the whole job, and
# `echo mastisk-ok` is a correct skill for "print a test message in the terminal". Without this the
# rule below throws away the one case where a bare echo is the right answer.
_ASKED_TO_PRINT = re.compile(r"\b(?:print|echo|say|display|output)\b", re.I)


def tool_body(output: str) -> str:
    """A tool's output with the shell's `exit_code=` line off.

    Every shell result carries it and it says nothing: a step only gets this far once it has already
    succeeded. Left in, it is the first thing the judge reads about every command.
    """
    return "\n".join(ln for ln in output.splitlines() if not ln.startswith("exit_code=")).strip()


def _taught_nothing(call: ToolCall, output: str, task: str) -> bool:
    """A step whose whole output was already inside the command that ran it.

    `echo "2 + 2"` exits 0 and prints `2 + 2`. Nothing was computed and nothing discovered — the
    answer came from the model while the step took the credit. Filed as a skill it teaches that
    arithmetic is done by echoing the question back, which is what "What is 2 plus 2?" became in
    procedural memory.

    Narrow on purpose. It is shell-only, it ignores a silent command (`open -a Safari` says nothing
    and works), and it steps aside when printing is what was asked for.
    """
    if call.name != "shell" or _ASKED_TO_PRINT.search(task):
        return False
    body = tool_body(output)
    if not body or body == "(no output)":
        return False  # silence is normal and often correct: `open -a Safari` says nothing and works
    return body in str(call.arguments.get("command", ""))


# `which lsof` says a binary is on the PATH. It does not say what it does, how to call it, or what
# the task needed from it. Asked to "look up the command to show which process is using a port", the
# whole procedure filed was `which lsof` — true, useless, and remembered as the way to do it.
_ONLY_EXISTENCE = re.compile(r"^(?:which|whereis|type|command\s+-v)\b", re.I)
# Unless proving the thing exists *was* the question, in which case it is the right answer. Note what
# is deliberately absent: "which". The task above opens with "look up the command to show which
# process..." and would exempt itself from a rule that matched the bare word.
_ASKED_IF_PRESENT = re.compile(r"\b(?:installed|installation|available|availability|present|exists?)\b",
                               re.I)


def _only_proved_it_exists(call: ToolCall, task: str) -> bool:
    """A step that establishes a command is on the PATH and nothing else."""
    if call.name != "shell" or _ASKED_IF_PRESENT.search(task):
        return False
    return bool(_ONLY_EXISTENCE.match(str(call.arguments.get("command", "")).strip()))


def _collapse_repeats(steps: list[tuple[ToolCall, str]]) -> list[tuple[ToolCall, str]]:
    """The model stutters — `system_info{"topic": "cpu"}` twice in a row. The skill should not
    teach the stutter."""
    out: list[tuple[ToolCall, str]] = []
    for call, text in steps:
        if out and out[-1][0].name == call.name and out[-1][0].arguments == call.arguments:
            continue
        out.append((call, text))
    return out

_TOKEN = re.compile(r"[a-z0-9][\w.+-]*")


def _values(text: str) -> set[str]:
    """Tokens of `text`, with trailing punctuation off.

    `.` has to be *inside* the token class or `15.1` and `example.com` split in half — which means a
    token at the end of a sentence keeps the full stop. That is not cosmetic: the answer "the build
    is 24B83." tokenised to `24b83.`, never matched the `24b83` in the query that produced it, and
    the one case this function exists to catch walked straight through it.
    """
    return {t.strip(".+-") for t in _TOKEN.findall(text.lower())} - {""}
# Only tokens carrying a digit count. An ordinary word shared between a tool's input and the answer
# means nothing — "macos" is in both whenever the question is about macOS. A digit is what makes a
# token a *value*: a version, a build, a count, an address. A value is what a procedure must not
# already be holding before it runs.
_HAS_DIGIT = re.compile(r"\d")


def _arg_strings(value: Any) -> list[str]:
    """Every string inside a tool's arguments, nested ones included.

    Strings only. `research{"max_results": 5}` is a knob on the procedure, not a claim about the
    world, and counting its `5` would flag any answer that happened to mention five of something.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _arg_strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _arg_strings(v)]
    return []


def procedure_knew_the_answer(calls: list[ToolCall], answer: str, task: str) -> list[str]:
    """Values a step was *given* that reappear in the answer but were never in the task.

    `research{"question": "What is the macOS build number for macOS 15.1 (24B83)?"}` answering "the
    build is 24B83" is not a procedure. Something already knew the build and wrote it into the query;
    the search only confirmed it. Re-run on another Mac the skill returns this Mac's answer, which is
    the one thing a procedure must never do.

    This is the half of "did the steps do the task" that needs no model: it is a fact about which
    strings went in and which came out, so it is exact, free, and runs first.
    """
    asked, said = _values(task), _values(answer)
    carried: list[str] = []
    for call in calls:
        for text in _arg_strings(call.arguments):
            for tok in _values(text):
                # len >= 2 drops the bare digits of `echo "7 * 6"`, where the operands are the task.
                if (len(tok) >= 2 and _HAS_DIGIT.search(tok)
                        and tok in said and tok not in asked and tok not in carried):
                    carried.append(tok)
    return carried


_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "verdict": {"enum": ["yes", "no"]}},
    "required": ["reason", "verdict"],
}

# Every line here was bought with a measurement, and the measurements were redone once because the
# first set was worthless: the fixtures were hand-written outputs like `memory: 16 GB`, which no tool
# on this machine produces. Scored against invented data the judge looked good and the small model
# looked sufficient; scored against what the tools really return, both claims fell over. What is
# below is measured on captured output from the live tools.
_JUDGE_PROMPT = """You are checking whether a procedure is worth remembering.

An assistant was given a task. It ran some tool steps, saw what they returned, and gave an answer.
Decide whether those steps are the right way to do this task.
Say "no" only when you can point to something specific that is wrong:
- a part of the task the steps never did
- a step that did something other than what the task asked
- a claim in the answer that nothing the steps returned supports
- a step whose own input already contained the answer

Otherwise say "yes". In particular, say "yes" when the answer works something out from what a step
returned -- doing the arithmetic, rounding a figure, picking one line out of many, or restating it
in plain words. That is reading the output, not going around it. A step that returns nothing can
still have done its job.
Example 1
Task: how much memory does this Mac have?
1. system_info: {{"topic": "memory"}}
   returned: Mach Virtual Memory Statistics: (page size of 16384 bytes) Pages free: 4053. Pages active: 192004.
Answer: This Mac has 16 GB of memory.
verdict: yes -- the figure is nowhere in that output, but it follows from the page size and counts.

Example 2
Task: open chrome and search hugging face in it
1. open: {{"target": "Google Chrome"}}
   returned: (no output)
Answer: I've opened Chrome.
verdict: no -- the task asked for two things and the steps did one.

Example 3
Task: what chip does this Mac have?
1. system_info: {{"topic": "cpu"}}
   returned: Networks: packets 117114298 in. Disks: 37576397 read. PID COMMAND %CPU MEM
Answer: The Mac has an Apple M3 chip.
verdict: no -- nothing in that output names a chip, so the answer came from somewhere else.

Now the real one.
Task: {task}
{steps}
Answer: {answer}"""


def judge_did_the_task(llm: LLM, cfg: Config, task: str, steps: list[tuple[ToolCall, str]],
                       answer: str) -> bool:
    """Ask the model whether these steps are how you do this task.

    Measured on ten turns built from output captured off the live tools — the junk this brain had to
    have deleted by hand, and the skills that had to survive. **9/10, stable across runs, and no
    false "yes" at all**, at about 3.6s on the main model. That cost falls only on turns that have
    already passed every cheaper gate, which is a small minority of them.

    Three things had to be unlearned to get there, and each was believed on bad evidence first:

    * **The fixtures have to be real.** The first round scored the judge against outputs invented by
      hand — `memory: 16 GB`, `cpu: Apple M3, 8 cores`. `system_info{"topic": "memory"}` actually
      returns raw `vm_stat` page counts, and `{"topic": "cpu"}` returns network and disk totals with
      no chip in them anywhere. On invented data this scored 13/16 and the small model looked like
      the right call. On real data the same prompt scored 6/10.
    * **The main model, not the fast one.** On the invented fixtures the 0.8b beat the 2B and that
      went in as settled. On real output the 0.8b is stuck at 6/10 however the prompt is framed —
      it rejected `uname` -> "It is Darwin." three times out of three, reasoning that "the answer
      claims it is 'Darwin', which is not what `uname` returns", with `returned: Darwin` directly
      above it in the prompt. It is not reading the output; it is defaulting to no and writing a
      justification afterwards.
    * **"When unsure, say no" is what produced that.** Inverting it — yes unless you can name a
      specific defect — is what took the main model from 7/10 to 9/10 and emptied the false-yes
      column. The conservative default belongs in what happens when there is *no verdict*, below,
      not in the question put to the model.

    The one case it still gets wrong is a false "no" on deriving 16 GB from `vm_stat` page counts,
    which is Example 1 of its own prompt. Summing seven numbers and multiplying by the page size is
    a real leap, and a judge that is suspicious of it is not being unreasonable.

    Treat the prompt below as load-bearing down to its blank lines. Two of them, added between the
    rules and the examples purely for readability, moved it from 9/10 to 7/10 and did it
    reproducibly. So 9/10 is this exact text's score, not the idea's, and anything that reads like
    tidying it up is a change that has to be re-measured rather than eyeballed.

    Unreachable, slow, or answering with something that is not a verdict all mean no. A refused
    skill comes back the next time the task does; a wrong one is recalled and followed.
    """
    rendered = "\n".join(f"{i}. {_step_text(c)}\n   returned: {tool_body(out) or '(no output)'}"[:400]
                         for i, (c, out) in enumerate(steps, 1))
    prompt = _JUDGE_PROMPT.format(task=task.strip()[:300], steps=rendered, answer=answer.strip()[:400])
    try:
        resp = llm.chat([{"role": "user", "content": prompt}], json_schema=_JUDGE_SCHEMA,
                        model=cfg.llm.model, temperature=0.0, keep_alive=cfg.llm.keep_alive)
        data = extract_json(resp.content)
        verdict = str(data.get("verdict", "")).strip().lower() if isinstance(data, dict) else ""
    except Exception as e:  # noqa: BLE001 — any failure to get a verdict is a "no"
        log.info("skill judge gave no verdict (%s); not filing", e.__class__.__name__)
        return False
    if verdict != "yes":
        log.info("skill judge refused %r: %s", task[:60],
                 str(data.get("reason", ""))[:160] if isinstance(data, dict) else verdict)
    return verdict == "yes"


def make_judge(llm: LLM, cfg: Config) -> Judge:
    """Bind the judge to a model so :func:`learn_skill` stays a plain function of the turn."""
    def judge(task: str, steps: list[tuple[ToolCall, str]], answer: str) -> bool:
        return judge_did_the_task(llm, cfg, task, steps, answer)

    return judge


# A refusal is the user's choice, not a fact about the world; re-asking next time is correct.
NOT_A_LESSON = {"declined", "deny"}

# These fail for reasons that say nothing about the approach — an empty search today is not evidence
# that searching is the wrong move tomorrow, and nobody being at the keyboard to answer a question is
# not evidence that asking was wrong. Recording either would teach Mastisk to stop looking, or to stop
# asking and start guessing — the two habits the lesson mechanism exists to prevent.
_TRANSIENT_TOOLS = {"web_search", "fetch_url", "research", "ask_user"}


def _step_text(call: ToolCall) -> str:
    if call.name == "shell":
        return f"shell: {call.arguments.get('command', '')}"
    if call.name == "applescript":
        return "applescript: " + " ".join(str(call.arguments.get("script", "")).split())[:200]
    return f"{call.name}: {json.dumps(call.arguments, ensure_ascii=False)[:200]}"


def learn_skill(brain: Brain, task: str, calls: list[ToolCall], results_ok: list[bool],
                outputs: list[str], answer: str, judge: Judge | None = None) -> tuple[str, str] | None:
    """File the steps as a repeatable procedure, if the task actually got done.

    The gates run cheapest first: the ones that read the turn's shape, then the exact check on what
    the steps were handed, and only then the model. Each one that fires saves the next its work.
    """
    if gave_up(answer):
        return None
    if not all(results_ok):
        return None  # a turn that had to recover is a lesson, not yet a procedure
    steps = [(c, out) for c, out in zip(calls, outputs, strict=True)
             if c.name not in _SKIP_TOOLS and c.name not in _NOT_A_SKILL_STEP
             and not _taught_nothing(c, out, task) and not _only_proved_it_exists(c, task)]
    steps = _collapse_repeats(steps)
    if not steps or len(steps) > 8:
        return None
    carried = procedure_knew_the_answer([c for c, _ in steps], answer, task)
    if carried:
        log.info("not a skill for %r: the steps were already carrying %s", task[:60], carried)
        return None
    if judge is not None and not judge(task, steps, answer):
        return None
    lines = "\n".join(f"{i}. {_step_text(c)}" for i, (c, _) in enumerate(steps, 1))
    content = f"Skill — task: {task.strip()[:300]}\nSteps that worked:\n{lines}"
    meta: dict[str, Any] = {"task": task[:500], "steps": [{"tool": c.name, "args": c.arguments} for c, _ in steps]}
    mem, action = brain.remember(content, Kind.PROCEDURAL, source="skill", meta=meta)
    mem.meta["successes"] = int(mem.meta.get("successes", 0)) + 1
    mem.importance = min(1.0, 0.5 + 0.05 * mem.meta["successes"])
    brain.update(mem)
    return mem.id, action


def learn_lesson(brain: Brain, task: str, call: ToolCall, error: str) -> tuple[str, str] | None:
    """Remember a tool call that was tried and failed, so the next similar task is warned off it."""
    if call.name in _SKIP_TOOLS or call.name in _TRANSIENT_TOOLS or not error.strip():
        return None
    content = (f"Lesson — task: {task.strip()[:300]}\n"
               f"Did NOT work: {_step_text(call)}\n"
               f"Error: {' '.join(error.split())[:300]}")
    meta: dict[str, Any] = {"task": task[:500], "failed": True, "tool": call.name,
                            "args": call.arguments, "error": error[:500]}
    mem, action = brain.remember(content, Kind.PROCEDURAL, source="lesson", meta=meta)
    mem.meta["failures"] = int(mem.meta.get("failures", 0)) + 1
    # A repeated failure matters more than a one-off, but never outranks a skill that works.
    mem.importance = min(0.45, 0.25 + 0.05 * mem.meta["failures"])
    brain.update(mem)
    return mem.id, action


def split_hints(hints: list[Recall]) -> tuple[list[Recall], list[Recall]]:
    """Separate skills that worked from lessons about what did not."""
    worked = [r for r in hints if not r.memory.meta.get("failed")]
    avoid = [r for r in hints if r.memory.meta.get("failed")]
    return worked, avoid


def skill_hints(brain: Brain, query: str, min_similarity: float, k: int = 2) -> list[Recall]:
    """Skills whose *task* (not their steps) matches the request. Retrieval counts as use only if offered."""
    res = brain.recall(query, k=k * 4, kinds=[Kind.PROCEDURAL], min_relevance=0.2, use_hot_fast_path=False,
                       reinforce=False)
    if not res.items:
        return []
    tasks = [str(r.memory.meta.get("task") or r.memory.content) for r in res.items]
    q = brain.embedder.embed_query(query)
    sims = brain.embedder.embed_documents(tasks) @ q
    ranked = sorted(((float(s), r) for s, r in zip(sims, res.items, strict=True) if s >= min_similarity),
                    key=lambda x: -x[0])
    # Reserve a slot for a lesson: otherwise k good skills always crowd out the one warning that matters.
    skills = [(s, r) for s, r in ranked if not r.memory.meta.get("failed")][:k]
    lessons = [(s, r) for s, r in ranked if r.memory.meta.get("failed")][:max(1, k // 2)]
    hits = skills + lessons
    for s, r in hits:
        r.relevance = s
        brain.reinforce(r.memory.id)
    return [r for _, r in hits]
