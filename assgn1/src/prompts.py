import json

CONFLICT_TYPES = {
    "contradictory_results": "The studies report opposing findings for the same question.",
    "methodological_disagreement": "Differences in methods, data, or experimental setups lead to different conclusions.",
    "replication_failure": "A later study cannot reproduce a result reported by an earlier study.",
    "definition_scope_mismatch": "The apparent conflict may come from different definitions, populations, or conditions.",
    "effect_size_disagreement": "Both studies find an effect in the same direction but estimate very different magnitudes.",
    "outdated_information": "A claim from an earlier paper is challenged by more recent evidence.",
}

SYSTEM_PROMPT = (
    "You are a careful scientific reviewer. You compare two research papers and identify "
    "where they disagree. You answer only with valid JSON."
)

OUTPUT_SPEC = (
    "Return a JSON object with exactly these keys:\n"
    '- "conflicting_claim": the main claim on which the two papers disagree (one sentence).\n'
    '- "conflict_type": exactly one of the labels below.\n'
    '- "explanation": two to four sentences explaining the disagreement.\n\n'
    "Allowed values for conflict_type:\n"
    + "\n".join(f"- {name}: {definition}" for name, definition in CONFLICT_TYPES.items())
)

OUTPUT_SPEC_S3 = (
    'Return one JSON object. First the key "analysis", an object with these string fields:\n'
    '  research_question, claim_a, claim_b, method_a, method_b, evidence_a, evidence_b, '
    "do_they_agree_on_direction (yes/no/unclear), later_paper_re_examines_earlier_claim (yes/no), "
    "key_difference.\n"
    'Then use your analysis to fill in the three final keys "conflicting_claim", '
    '"conflict_type" and "explanation" as specified below.\n\n' + OUTPUT_SPEC
)

# ---- S2 worked example: invented, different field, label not used in the evaluation set ----
EXAMPLE_A = (
    "In a randomized trial of 40 adults with mild depression, a 12-week supervised aerobic "
    "exercise programme reduced depression scores dramatically compared with a waiting-list "
    "control (standardized mean difference 1.1). We conclude that exercise is a highly "
    "effective treatment for depression."
)
EXAMPLE_B = (
    "We pooled 30 randomized trials (n = 2,100) of exercise interventions for depression. "
    "Exercise reduced depression scores relative to control, but the pooled effect was small "
    "(standardized mean difference 0.3). Small trials reported much larger effects than large "
    "trials, suggesting that earlier estimates were inflated."
)
EXAMPLE_ANSWER = (
    '{"conflicting_claim": "How large the antidepressant effect of exercise is: Paper A '
    'reports a very large effect (SMD 1.1), Paper B a small one (SMD 0.3).", '
    '"conflict_type": "effect_size_disagreement", '
    '"explanation": "Both papers find that exercise reduces depression scores, so they agree '
    "on the direction of the effect. They disagree strongly about its magnitude. Paper A's "
    "estimate comes from a single small trial, while Paper B pools 30 trials and shows that "
    'small trials systematically overestimate the effect."}'
)


def format_papers(abstract_a: str, abstract_b: str) -> str:
    return f"=== PAPER A ===\n{abstract_a.strip()}\n\n=== PAPER B ===\n{abstract_b.strip()}"


INSTRUCTION = (
    "Below are the abstracts of two scientific papers (Paper A and Paper B) that address the "
    "same research question but reach different conclusions. Identify the scientific conflict "
    "between the two papers."
)

S3_INSTRUCTION = (
    "Below are the abstracts of two scientific papers (Paper A and Paper B) that address the "
    "same research question but reach different conclusions. Work through the comparison step "
    "by step before deciding: state what each paper claims, how each one tested its claim, and "
    "what concrete evidence each reports. Then decide which type of disagreement this is."
)


def build_messages(strategy: str, abstract_a: str, abstract_b: str) -> list[dict]:
    papers = format_papers(abstract_a, abstract_b)
    system = {"role": "system", "content": SYSTEM_PROMPT}

    if strategy == "S1_zero_shot":
        user = f"{INSTRUCTION}\n\n{papers}\n\n{OUTPUT_SPEC}"
        return [system, {"role": "user", "content": user}]

    if strategy == "S2_few_shot":
        example_user = f"{INSTRUCTION}\n\n{format_papers(EXAMPLE_A, EXAMPLE_B)}\n\n{OUTPUT_SPEC}"
        user = f"{INSTRUCTION}\n\n{papers}\n\n{OUTPUT_SPEC}"
        return [
            system,
            {"role": "user", "content": example_user},
            {"role": "assistant", "content": EXAMPLE_ANSWER},
            {"role": "user", "content": user},
        ]

    if strategy == "S3_structured":
        user = f"{S3_INSTRUCTION}\n\n{papers}\n\n{OUTPUT_SPEC_S3}"
        return [system, {"role": "user", "content": user}]

    if strategy == "S4_multi_shot":
        messages = [system]
        for a, b, answer in MULTI_EXAMPLES:
            messages.append({"role": "user", "content": f"{INSTRUCTION}\n\n{format_papers(a, b)}\n\n{OUTPUT_SPEC}"})
            messages.append({"role": "assistant", "content": answer})
        messages.append({"role": "user", "content": f"{INSTRUCTION}\n\n{papers}\n\n{OUTPUT_SPEC}"})
        return messages

    raise ValueError(f"unknown strategy: {strategy}")


# ---- S4: four invented worked examples from unrelated fields, four different labels ----
def _example(claim: str, label: str, explanation: str) -> str:
    return json.dumps({"conflicting_claim": claim, "conflict_type": label, "explanation": explanation})


MULTI_EXAMPLES = [
    (EXAMPLE_A, EXAMPLE_B, EXAMPLE_ANSWER),
    (
        "In three field trials on different farms, treating wheat seed with the soil fungus strain F7 "
        "raised grain yield by about 20%. We recommend F7 seed treatment for commercial wheat production.",
        "We repeated the three field trials of the F7 study with the same protocol, cultivar and sites over "
        "two growing seasons. Yield with F7 differed from untreated controls by 0.8% (95% CI -2.0 to 3.6), "
        "so the reported 20% increase was not reproduced.",
        _example(
            "Whether treating wheat seed with fungus strain F7 raises grain yield by about 20%.",
            "replication_failure",
            "Paper B repeats Paper A's field trials with the same protocol, cultivar and sites. It does not "
            "find the reported yield gain (0.8%, CI -2.0 to 3.6). A later study failing to reproduce an "
            "earlier result under the same conditions is a replication failure.",
        ),
    ),
    (
        "In a double-blind trial of 800 adults with hypertension, drug D lowered systolic blood pressure "
        "by 8 mmHg compared with placebo.",
        "In a double-blind trial of 900 adults with hypertension using the same dose of drug D, systolic "
        "blood pressure was 3 mmHg higher than with placebo.",
        _example(
            "Whether drug D lowers or raises systolic blood pressure in adults with hypertension.",
            "contradictory_results",
            "Both papers test the same drug in a similar population with a similar design, and they find "
            "opposite effects: a reduction of 8 mmHg versus an increase of 3 mmHg. Nothing in the abstracts "
            "points to a difference in method, so the findings simply contradict each other.",
        ),
    ),
    (
        "Trip diaries from 5,000 households show that households that shop online make fewer car trips "
        "per week. We conclude that online shopping reduces car travel.",
        "We tracked 3,000 households with GPS loggers. Online shoppers made as many car trips as other "
        "households; self-reported diaries missed short trips, which made online shoppers look like they "
        "travelled less.",
        _example(
            "Whether online shopping reduces the number of car trips households make.",
            "methodological_disagreement",
            "Paper A relies on self-reported trip diaries, Paper B on GPS tracking. Paper B shows that the "
            "diary method under-reports short trips, which explains the apparent reduction. The conflict "
            "comes from how travel was measured, not from a real difference in behaviour.",
        ),
    ),
]

# ---- S5: two stages. Stage 1 summarises each abstract alone; stage 2 compares the summaries. ----
EXTRACT_INSTRUCTION = (
    "Read the abstract of one scientific paper and extract what is needed to compare it with another "
    "paper later. Use only what the abstract says; write \"not stated\" where it is silent.\n"
    'Return a JSON object with the string keys "research_question", "main_claim", "method", '
    '"concrete_results" (numbers or named experiments, if given), and "relation_to_prior_work" '
    "(does the paper repeat, re-test or challenge earlier work? whose, and in what way?)."
)

COMPARE_INSTRUCTION = (
    "Below are structured summaries of two scientific papers (Paper A and Paper B) that address the same "
    "research question but reach different conclusions. Compare the summaries and identify the scientific "
    "conflict between the two papers."
)


def build_extraction_messages(abstract: str) -> list[dict]:
    user = f"{EXTRACT_INSTRUCTION}\n\n=== ABSTRACT ===\n{abstract.strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_comparison_messages(summary_a: str, summary_b: str) -> list[dict]:
    papers = f"=== PAPER A (summary) ===\n{summary_a.strip()}\n\n=== PAPER B (summary) ===\n{summary_b.strip()}"
    user = f"{COMPARE_INSTRUCTION}\n\n{papers}\n\n{OUTPUT_SPEC}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


STRATEGIES = ["S1_zero_shot", "S2_few_shot", "S3_structured", "S4_multi_shot", "S5_two_stage"]
