"""Quiz question style: what kind of diagram this is, and how its questions should be worded.

The graph only says "A points to B". What an arrow MEANS depends on the diagram: in a food web it means
"A is eaten by B" (energy flows from food to eater, the AI2D convention), in a life cycle "A becomes B", in a
process "B comes after A", in a system "A sends to B". The style changes only the WORDING of a question and
adds a few concept questions that make sense for that kind of diagram; every answer key is still computed
from the graph (studylens/quiz.py). Detection is deterministic (title, labels, shape) and the student can
override it in the quiz panel.
"""

from __future__ import annotations

import re

import networkx as nx

from .schema import DiagramGraph

STYLES = ("food_web", "cycle", "process", "system", "generic")
STYLE_NAMES = {"food_web": "Food web", "cycle": "Cycle", "process": "Process / pipeline", "system": "System / architecture",
               "generic": "Generic"}

_ORGANISMS = set("""grass algae plant plants phytoplankton zooplankton seaweed kelp tree trees shrub berries seeds acorn
acorns leaves flower flowers rabbit rabbits hare fox foxes hawk hawks eagle owl snake snakes frog frogs toad mouse mice rat
deer wolf wolves bear fish heron shark seal whale krill shrimp snail snails worm worms beetle spider bird birds squirrel
cricket grasshopper grasshoppers lion zebra gazelle cow goat sheep insect insects caterpillar fungi mushroom decomposers
bacteria crab clam mussel otter penguin plankton duck lizard bat bee moth ant tuna salmon minnow tadpoles flea""".split())
_STAGES = set("""egg eggs larva pupa adult tadpole froglet caterpillar chrysalis cocoon nymph seed seedling sprout sapling
evaporation condensation precipitation collection runoff infiltration transpiration interphase prophase metaphase
anaphase telophase cytokinesis magma sediment sedimentary igneous metamorphic nebula protostar""".split())
_SYSTEM = set("""server servers client clients database db api gateway router cache service services queue browser cloud
firewall switch modem internet frontend backend cli web proxy dns cdn storage container kubernetes microservice
load balancer laptop phone wifi app transformer substation transmission grid power generator turbine meter""".split())
_PROCESS = set("""start end begin finish input output build test deploy commit review merge parse compile lexer parser
tokens optimize optimizer codegen request response mouth esophagus stomach intestine step stage approve submit
hypothesis experiment observation conclusion analyze design plan requirements implementation verification maintenance
order payment shipping delivery invoice""".split())

_TITLE = {
    "food_web": ("food chain", "food web", "energy flow", "predator", "prey", "trophic", "ecosystem"),
    "cycle": ("cycle",),
    "process": ("process", "pipeline", "flowchart", "flow chart", "steps", "stages", "procedure", "method", "algorithm",
                "workflow", "path of", "how ", "model"),
    "system": ("architecture", "system", "network", "infrastructure", "service", "grid", "topology", "electricity", "power"),
}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9-]*", s.lower())


def _title(graph: DiagramGraph) -> str:
    return " ".join(t.get("text", "") for t in graph.texts if t.get("role") == "title")


def is_closed_cycle(G: nx.DiGraph) -> bool:
    """One loop through every part: each part has exactly one arrow in and one out, and all are connected."""
    return (G.number_of_nodes() >= 3 and all(G.in_degree(v) == 1 and G.out_degree(v) == 1 for v in G)
            and nx.is_strongly_connected(G))


# Arrow labels that point to a kind of diagram.
_BRANCH = {"yes", "no", "true", "false", "y", "n", "pass", "fail", "valid", "invalid"}
_MESSAGES = set("""query answer request response reply task summary action feedback message messages data call
result results event events command commands token tokens packet packets signal signals input output prompt
api http rpc sql write read publish subscribe""".split())


def detect_style(graph: DiagramGraph, title: str | None = None) -> tuple[str, str]:
    """(style, reason). Title words count most, then part labels, then the shape of the graph."""
    G = graph.to_networkx()
    t = (title if title is not None else _title(graph)).lower()
    labels = [w for n in graph.nodes for w in _words(n.label)]
    label_text = " ".join(n.label.lower() for n in graph.nodes)
    score = {s: 0.0 for s in STYLES}
    why: dict[str, list[str]] = {s: [] for s in STYLES}
    for s, keys in _TITLE.items():
        hit = [k.strip() for k in keys if k in t]
        if hit:
            score[s] += 3
            why[s].append(f"title mentions “{hit[0]}”")
    for s, vocab in (("food_web", _ORGANISMS), ("cycle", _STAGES), ("system", _SYSTEM), ("process", _PROCESS)):
        hits = sorted({w for w in labels if w in vocab or w.rstrip("s") in vocab})
        if "load balancer" in label_text and s == "system":
            hits.append("load balancer")
        share = len(hits) / max(1, len(graph.nodes))
        if hits:
            score[s] += 3 * share + 0.5 * min(len(hits), 3)
            why[s].append("parts such as " + ", ".join(hits[:3]))
    # arrow labels (studylens/arrow_labels.py): yes/no branches mean a flowchart; message words mean a system
    rels = {e.relation.strip().lower() for e in graph.edges if e.relation and e.relation != "points_to"}
    if rels & _BRANCH:
        score["process"] += 2.5
        why["process"].append("arrows labelled " + " / ".join(sorted(rels & _BRANCH)[:2]))
    msg = sorted(r for r in rels if r in _MESSAGES or set(r.split()) & _MESSAGES)
    if msg:
        score["system"] += 2 + 0.5 * min(len(msg) - 1, 2)
        why["system"].append("arrows labelled " + ", ".join(msg[:3]))
    if is_closed_cycle(G):
        score["cycle"] += 2.5
        why["cycle"].append("the arrows form one closed loop")
    elif G.number_of_nodes() and nx.is_directed_acyclic_graph(G):
        score["process"] += 0.5
    best = max(STYLES[:-1], key=lambda s: score[s])
    if score[best] < 2:
        return "generic", "no clear diagram type: neutral wording"
    if best == "food_web" and is_closed_cycle(G) and "cycle" in t:
        best = "cycle"
    return best, "; ".join(why[best])


# Wording per style. Placeholders: {x}, {y}, {z} are the labels of check["x"], check["y"], check["z"].
# Ops (check["op"]) from studylens/quiz.py; a missing entry keeps the neutral wording.
PHRASES: dict[str, dict[str, str]] = {
    "food_web": {
        "successors": "Which organism eats {x}?",
        "predecessors": "What does {x} eat?",
        "sources": "Which organism is a producer: it does not eat anything in this food web?",
        "sinks": "Which organism is the top predator: nothing in this food web eats it?",
        "edge": "{y} eats {x}.",
        "path": "Energy from {x} eventually reaches {y}.",
        "what_if": "If {x} disappeared, which organism could no longer get energy from {y}?",
        "what_if_count": "If {x} disappeared, how many organisms could no longer get energy from {y}?",
        "what_if_tf": "If {x} disappeared, energy could still flow from {y} to {z}.",
        "bottleneck": "All the energy that flows from {x} to {y} passes through which organism?",
        "fill_gap": "Complete the food chain: {x} → ? → {y}",
        "order": "Which of these is a food chain in this diagram (each arrow goes from food to eater)?",
        "path_len": "How many feeding steps separate {x} from {y}?",
        "not_upstream": "Which of these is NOT a source of energy for {x}, even indirectly?",
        "hub_in": "Which organism eats the most different things in this food web?",
        "hub_out": "Which organism is food for the most other organisms?",
        "loop": "Which organism is on a loop: following the arrows from it leads back to it?",
        "starve": "If {x} disappeared, which organism would run out of food?",
        "starve_count": "If {x} disappeared, how many organisms would run out of food?",
    },
    "cycle": {
        "successors": "Which stage comes right after {x}?",
        "predecessors": "Which stage comes right before {x}?",
        "sources": "Which stage comes first: no stage leads to it?",
        "sinks": "Which stage is the last one: it leads to no other stage?",
        "edge": "{y} comes right after {x}.",
        "path": "Starting from {x}, the cycle eventually reaches {y}.",
        "what_if": "If the cycle were blocked at {x}, which stage could no longer follow {y}?",
        "what_if_count": "If the cycle were blocked at {x}, how many stages could no longer follow {y}?",
        "what_if_tf": "If the cycle were blocked at {x}, {y} could still lead to {z}.",
        "bottleneck": "Going from {x} to {y}, which stage cannot be skipped?",
        "fill_gap": "Fill in the missing stage: {x} → ? → {y}",
        "order": "Which sequence of stages is in the right order?",
        "path_len": "How many steps does it take to get from {x} to {y}?",
        "not_upstream": "Which of these stages does NOT lead to {x}?",
        "hub_in": "Which stage has the most stages leading into it?",
        "hub_out": "Which stage leads to the most other stages?",
        "is_cycle": "This diagram is a closed cycle: following the arrows from any stage brings you back to it.",
        "cycle_len": "How many stages make up one full cycle?",
    },
    "process": {
        "successors": "Which step comes right after {x}?",
        "predecessors": "Which step comes right before {x}?",
        "sources": "Which step starts the process?",
        "sinks": "Which step is the final result of the process?",
        "edge": "{y} comes directly after {x}.",
        "path": "{x} eventually leads to {y}.",
        "what_if": "If the {x} step failed, which step could no longer happen after {y}?",
        "what_if_count": "If the {x} step failed, how many steps could no longer happen after {y}?",
        "what_if_tf": "If the {x} step failed, {y} could still lead to {z}.",
        "bottleneck": "Every route from {x} to {y} must pass through which step?",
        "fill_gap": "Fill in the missing step: {x} → ? → {y}",
        "order": "Which sequence of steps is in the right order?",
        "path_len": "At least how many steps does it take to get from {x} to {y}?",
        "not_upstream": "Which of these steps does NOT come before {x} on any route?",
        "hub_in": "Which step combines inputs from the most steps?",
        "hub_out": "Which step branches out to the most next steps?",
        "loop": "Which step is part of a loop that repeats?",
        "is_cycle": "This process loops back on itself: following the arrows from any step returns to it.",
    },
    "system": {
        "successors": "Which component does {x} send to directly?",
        "predecessors": "Which component sends directly to {x}?",
        "sources": "Which component is an entry point: nothing sends to it?",
        "sinks": "Which component only receives: it sends to nothing?",
        "edge": "{x} sends directly to {y}.",
        "path": "{x} can eventually reach {y} through the system.",
        "what_if": "If {x} went down, which component could {y} no longer reach?",
        "what_if_count": "If {x} went down, how many components could {y} no longer reach?",
        "what_if_tf": "If {x} went down, {y} could still reach {z}.",
        "bottleneck": "Which component is a single point of failure between {x} and {y}?",
        "fill_gap": "Fill in the missing hop: {x} → ? → {y}",
        "order": "Which sequence is a valid route through the system?",
        "path_len": "What is the fewest number of hops from {x} to {y}?",
        "not_upstream": "Which of these components can NOT send anything to {x}, even through others?",
        "hub_in": "Which component receives from the most other components?",
        "hub_out": "Which component sends to the most other components?",
        "loop": "Which component is part of a feedback loop?",
    },
}

# Concept questions asked first for each style (in a shuffled order), then the general reasoning questions.
STYLE_FIRST = {
    "food_web": ["starve", "starve_count", "sources", "sinks", "hub_in", "hub_out"],
    "cycle": ["cycle_len", "is_cycle", "successors", "predecessors"],
    "process": ["sources", "sinks", "what_if_count", "is_cycle"],
    "system": ["bottleneck", "what_if", "sources", "hub_in"],
    "generic": [],
}
# Templates that say nothing useful in a closed cycle ("you eventually reach X" is always true there).
CLOSED_CYCLE_SKIP = {"path", "sources", "sinks", "not_upstream", "loop"}


def phrase(item: dict, style: str, label) -> str | None:
    """The question in this style's words, or None to keep the neutral wording."""
    c = item["check"]
    op = c["op"]
    if item["template"] in ("hub_in", "hub_out"):
        op = item["template"]
    tmpl = PHRASES.get(style, {}).get(op)
    if not tmpl:
        return None
    lab = lambda k: label(c[k]) if c.get(k) is not None else ""  # noqa: E731
    return tmpl.format(x=lab("x"), y=lab("y"), z=lab("z"))
