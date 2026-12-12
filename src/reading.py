import os
import re
from llm import build_messages as baseline_messages, call_llm, option_letters, extract_letter

PROMPTS = {'base': 'You are answering a multiple-choice question. Use the supplied context when it is '
         'relevant. If no supporting context is supplied, use your own knowledge. Give a brief '
         'explanation, then end with exactly one line in the form [ANSWER]: (X) where X is the '
         'letter of the single best option.',
 'stepwise_v2': 'You are answering a multiple-choice question.\n'
                'Work through it step by step:\n'
                '1. State exactly what is asked. If the question contains NOT, EXCEPT, LEAST, '
                'FALSE or a similar word, say so and remember that you are looking for the option '
                'that does NOT fit.\n'
                '2. If it is a calculation or a case to which a rule applies, list the given facts '
                'or numbers, apply the relevant rule, formula or definition, and calculate '
                'explicitly. If it is a factual or conceptual question, recall the specific fact, '
                'definition or theory the question is about.\n'
                '3. Narrow the options down to the two most plausible ones and compare them '
                'directly before choosing.\n'
                'Use the supplied context only if it directly addresses the question; do not '
                'choose an option just because its words appear in the context.\n'
                'Keep the work concise, then end with exactly one line in the form [ANSWER]: (X) '
                'where X is the letter of the single best option.'}
PROMPTS['regulation_v1'] = """당신은 제공된 대학 학칙을 근거로 객관식 문제에 답하는 역할입니다.
1. 질문의 정확한 대상과 요구 사항을 먼저 확인하십시오. 옳은 것, 옳지 않은 것, 예외, 불가능한 것 중 무엇을 묻는지 명시하십시오.
2. 검색된 근거에서 질문 대상에 직접 대응하는 조·항·호와 적용 조건을 찾으십시오. 유사하지만 대상이 다른 조항을 혼동하지 마십시오. 입학 연도, 시행일, 개정일, 부칙 및 예외는 질문에 실제로 적용되는 경우에만 반영하십시오.
3. 각 선택지를 개별적으로 근거와 대조하여 일치, 불일치 또는 근거 부족으로 판단하십시오. 참조 조항의 내용이 제공되지 않았다면 그 내용을 지어내지 마십시오.
4. 날짜, 숫자, 단위, 성적점 및 계산을 다시 확인하십시오. 계산이 필요한 경우 식과 결과를 명시하고, 부등호와 범위의 포함 여부를 확인하십시오.
5. 질문이 요구하는 방향과 선택지별 판단을 대조하여 하나의 답을 선택하십시오. 근거가 불충분해도 제공된 자료에 가장 잘 부합하는 선택지를 고르되, 없는 조항을 만들어 내지 마십시오.
6. 설명에서 판단한 선택지와 마지막 정답 문자가 일치하는지 확인하십시오. 설명은 간결하게 작성하십시오.
마지막 줄은 반드시 [ANSWER]: (X) 형식으로 작성하십시오. X는 실제 선택지 중 하나의 대문자이며, 정답 태그는 응답에 한 번만 사용하십시오."""
PROMPTS['regulation_v2'] = PROMPTS['regulation_v1'].replace(
    "마지막 줄은 반드시",
    '7. 규정의 효과를 구분하십시오. 기준값 변경, 허용 기간 연장, 계산 대상 제외, 의무 면제, 조건부 허용은 서로 다른 효과입니다.\n8. 질문에 명시되지 않은 수치, 기간, 대상 또는 상황을 임의로 가정하지 마십시오. 각 선택지가 직접 충족하는 조건과 추가 가정이 있어야 성립하는 조건을 구분하십시오.\n9. 선택한 답이 질문의 조건을 충족하지 못하는 반례가 규정상 가능한지 검토하십시오. 단순히 가능성이 있거나 규정에 언급된다는 이유로 선택하지 말고, 질문이 요구하는 효과에 가장 직접적으로 부합하는 선택지를 고르십시오. 질문이 가능 여부를 묻는 경우에는 가능성을 충분조건과 혼동하지 마십시오.\n' + "마지막 줄은 반드시",
    1,
)
LONG_CHARS = 600

def ewha_prompt_name():
    name = os.environ.get('EWHA_READING_PROMPT', 'base')
    if name not in ('base', 'regulation_v1', 'regulation_v2'):
        raise ValueError(f'Unsupported EWHA_READING_PROMPT: {name}')
    return name

def question_stem(prompt):
    m = re.search(r"\(A\)", prompt)
    return re.sub(r"^QUESTION\s*\d+\)\s*", "", (prompt[:m.start()] if m else prompt).strip())

def select_prompt(prompt, route):
    if route not in ('ewha', 'mmlu'):
        raise ValueError(f'Unknown route: {route}')
    length = len(question_stem(prompt))
    name = ewha_prompt_name() if route == 'ewha' else ('base' if length > LONG_CHARS else 'stepwise_v2')
    return name, length


def build_reading_messages(prompt, context, route):
    name, length = select_prompt(prompt, route)
    messages = baseline_messages(prompt, context)
    messages[0] = {'role': 'system', 'content': PROMPTS[name]}
    return messages, {'reading_prompt': name, 'stem_chars': length,
                      'long_chars': LONG_CHARS, 'reading_version': {'regulation_v1': 'E02_regulation_v1', 'regulation_v2': 'E04R_regulation_v2'}.get(name, 'V7_len_v2')}


def generate_answer(client, prompt, context, route):
    messages, info = build_reading_messages(prompt, context, route)
    raw = call_llm(client, messages, retries=1)
    valid = option_letters(prompt)
    letter, how = extract_letter(raw, valid)
    if letter is None:
        letter, how = valid[0], 'fallback'
    return letter, {**info, 'raw_response': raw, 'parsed': letter,
                    'parse_method': how, 'valid_options': valid}
