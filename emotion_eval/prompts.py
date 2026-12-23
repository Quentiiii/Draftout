"""分类提示词：其他模块可直接导入，填入候选类别后作为参数传递。"""

EMOTION_PROMPT = (
    "What is the primary emotion conveyed by the Image?\n"
    "Choose exactly one label from: {labels}.\n"
    "Reply with only that label, using the capitalization shown above, without any explanation."
)

DEEPSEEK_EMOTION_PROMPT = (
    "What is the primary emotion conveyed by the Image?\n"
    "Choose exactly one label from: {labels}.\n"
    "First, briefly explain the visual evidence for your choice in 2-4 sentences, "
    "placing the explanation inside <draft> and </draft>.\n"
    "Then give your final answer inside \\boxed{{}}, using exactly one label "
    "with the capitalization shown above.\n"
    "Use exactly the following format, with no text outside it:\n"
    "<draft>\nYour explanation.\n</draft>\n"
    "\\boxed{{LABEL}}"
)

EMOTION_ANALYSIS_DRAFT_PROMPT = (
    "What is the primary emotion conveyed by the image?\n"
    "Choose exactly one label from: {labels}.\n"
    "First, List 1-3 emotion-relevant analysis angles for this image in <draft>...</draft>, without analysis. " 
    "Then jointly analyze the visible evidence from these angles in one concise paragraph to infer the emotion. "
    "Finally, output the chosen label in \\boxed{{}}."
)

GRPO_PROMPT = (
    "What is the primary emotion conveyed by the image?\n"
    "Choose exactly one label from: {labels}.\n"
    "Think step by step about the visible evidence to infer the emotion. "
    "Finally, output the chosen label in \\boxed{{}}."
)

# EMO-R3's prepare_data.QUESTION plus format_prompt/emor3.jinja, rendered with
# Template(template.strip()).render(content=question). Predictors insert the
# image placeholder and its following newline; preserve all remaining spacing.
EMOR3_PROMPT = (
    "What is the primary emotion conveyed by the image?\n"
    "Choose exactly one label from: {labels}.\n\n"
    "You First think the emotional meaning step by step, and then provide the final answer.\n\n"
    "The reasoning process MUST follow the structure below:\n"
    "<step1>Identify what in the scene could trigger emotion (action, face, environment).</step1>\n"
    "<step2>Describe how a human would feel about it.</step2>\n"
    "<step3>Conclude if the emotion is positive or negative, and if it's high or low arousal.</step3>\n\n"
    "The final answer MUST BE put in \\boxed{{}}."
)
