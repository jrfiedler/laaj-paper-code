import re


ANSWER_RE_1 = re.compile(r"(?:T|t)he [a-z ]*answer is[a-z ]*[:\s]*\(?([A-Ja-j])\)?")
ANSWER_RE_2 = re.compile(r"(?:A|a)nswer:\s+\(?([A-Ja-j])\)?")


def find_last_answer(response: str | None) -> re.Match | None:
    if response is None:
        return None
    last_match = None
    for match in ANSWER_RE_1.finditer(response):
        last_match = match
    if last_match is None:
        for match in ANSWER_RE_2.finditer(response):
            last_match = match
    return last_match


def extract_answer(response: str | None) -> str | None:
    last_match = find_last_answer(response)
    return last_match.group(1).upper() if last_match else None