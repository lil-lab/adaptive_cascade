import json
import os
import re

import prompts


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def squeeze(s):
    return re.sub(r"\s+", " ", s.strip())


# The teacher writes <thought>...</thought>, Qwen3 writes <think>...</think>. A response often has only the closing tag.
CLOSE_TAG = re.compile(r"</(?:thought|think)\s*>", re.IGNORECASE)
OPEN_TAG = re.compile(r"<(?:thought|think)\b[^>]*>", re.IGNORECASE)
PAIRED_BLOCK = re.compile(r"<(?:thought|think)\b[^>]*>.*?</(?:thought|think)\s*>", re.IGNORECASE | re.DOTALL)
FIRST_THINK_CLOSE = re.compile(r"</think\s*>", re.IGNORECASE)
ANSWER_MARKER = re.compile(r"####\s|final answer\s*:", re.IGNORECASE)


def budget_forced_answer_region(text):
    stripped = (text or "").strip()
    m = FIRST_THINK_CLOSE.search(stripped)
    if not m:
        return ""
    tail = PAIRED_BLOCK.sub(" ", stripped[m.end():])
    tail = OPEN_TAG.split(tail)[0]
    return CLOSE_TAG.sub(" ", tail).strip()


def strip_reasoning(text):
    stripped = text.strip()
    if not stripped:
        return stripped
    matches = list(CLOSE_TAG.finditer(stripped))
    if matches:
        tail = stripped[matches[-1].end():].strip()
        if not ANSWER_MARKER.search(tail):
            forced = budget_forced_answer_region(stripped)
            if forced and ANSWER_MARKER.search(forced):
                return "\n" + forced
        if tail:
            return "\n" + tail
    return PAIRED_BLOCK.sub("", stripped).strip()


def visible(text):
    return strip_reasoning(text.strip()) or text.strip()


class Task:
    kind = "text"

    def __init__(self, data):
        self.rows = read(os.path.join(data, f"{self.name}.jsonl"))
        cache = read(os.path.join(data, "teacher_cache", f"{self.name}.jsonl"))
        self.teacher = {r["id"]: r["response"] for r in cache}

    def extract(self, row, text):
        if not text:
            return ""
        v = visible(text)
        label = self.parse(row, v)
        if label:
            return label
        parts = v.strip().split(self.prefix, 1)
        return parts[1].strip() if len(parts) == 2 else v

    def agree(self, row, a, b):
        return a.strip().lower() == b.strip().lower()


class Classification(Task):
    kind = "label"
    prefix = "Intent:"

    def user(self, row):
        return f"Query: {row['text']}"

    def parse(self, row, text):
        body = text.lower()
        return next((x for x in sorted(self.labels, key=len, reverse=True) if x in body), None)

    def correct(self, row, label):
        return self.agree(row, label, row["answer"])


class Banking77(Classification):
    name = "banking77"
    labels = prompts.BANKING77


class Clinc150(Classification):
    name = "clinc150"
    labels = prompts.CLINC150


class MiniCheck(Task):
    name = "minicheck"

    def user(self, row):
        return prompts.MINICHECK_USER.replace("[DOCUMENT]", row["doc"]).replace("[CLAIM]", row["claim"])

    def parse(self, row, text):
        m = re.search(r"(?im)^[^\S\r\n]*(?:final\s*answer\s*[:\-]\s*)?(yes|no)\b", text) or re.search(r"(?i)\b(yes|no)\b", text)
        return m.group(1).lower() if m else "no_answer"

    def correct(self, row, label):
        return label == row["answer"]


def number(s):
    s = s.strip().replace(",", "")
    if s.endswith("%"):
        s = s[:-1].strip()
    try:
        return float(s)
    except ValueError:
        return None


class TableBench(Task):
    name = "tablebench"
    prefix = "Final Answer:"

    def user(self, row):
        return row["question"]

    def parse(self, row, text):
        found = re.findall(r"Final Answer:\s*([^\n]+)", text.strip())
        return found[-1].strip() if found else text.strip()

    def agree(self, row, a, b):
        x, y = number(a), number(b)
        if x is not None and y is not None:
            return abs(x - y) <= 0.001 * max(1.0, abs(x))
        return squeeze(a).lower() == squeeze(b).lower()

    def correct(self, row, label):
        return self.agree(row, row["answer"], label)


def final(text):
    text = text.strip()
    m = re.search(r"(?:^|\n)\s*final\s*answer\s*:?\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else text


def letter(s):
    s = s.strip()
    if not s or s[0].upper() not in "ABCD":
        return None
    if len(s) > 1 and s[1].isalnum():
        return None
    return s[0].upper()


SPECIES = re.compile(r"^[0-9]*[A-Za-z(\[](?:[A-Za-z0-9()\[\]*\u00b7]|\([0-9]*[+-][0-9]*\))*(?:[+-][0-9]*)?$")


def clean_equation(s):
    s = s.strip()
    s = re.sub(r"^\\[(\[]|\\[)\]]$", "", s).strip()
    for arrow in ("\\longrightarrow", "\\rightarrow", "\\to", "->", "\u2192"):
        s = s.replace(arrow, "=")
    s = re.sub(r"\\(?:text|mathrm|mathit|ce)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"[_^]\{([^{}]*)\}", r"\1", s)
    for ch in "_^${}\\`":
        s = s.replace(ch, "")
    return s


def equation_region(text):
    spaced = re.sub(r"\+(?=[0-9]*[A-Za-z(\[])", " + ", text)
    spaced = re.sub(r"(?<=[A-Za-z0-9)\]])\+(?=\s|$)", "+ ", spaced)
    spaced = re.sub(r"=", " = ", spaced)
    tokens = [t.strip(".,;:!?'\"`") for t in spaced.split()]
    merged = []
    k = 0
    while k < len(tokens):
        if tokens[k].isdigit() and k + 1 < len(tokens) and SPECIES.match(tokens[k + 1]) and not tokens[k + 1].isdigit():
            merged.append(tokens[k] + tokens[k + 1])
            k += 2
        else:
            merged.append(tokens[k])
            k += 1
    tokens = merged
    best = ""
    i = 0
    while i < len(tokens):
        if not SPECIES.match(tokens[i]):
            i += 1
            continue
        run = [tokens[i]]
        j = i + 1
        while j + 1 < len(tokens) and tokens[j] in ("+", "=") and SPECIES.match(tokens[j + 1]):
            run.extend([tokens[j], tokens[j + 1]])
            j += 2
        if "=" in run:
            candidate = "".join(run)
            if len(candidate) > len(best):
                best = candidate
        i = max(j, i + 1)
    return best


def equation(s):
    return re.sub(r"\s+", "", clean_equation(equation_region(clean_equation(s))))


def equations_agree(a, b):
    ca = equation(a)
    return bool(ca) and ca == equation(b)


class Chemistry(Task):
    name = "chemistry"
    prefix = "Answer:"

    def user(self, row):
        return f"Problem: {row['question']}\nAnswer:"

    def parse(self, row, text):
        got = final(text)
        return (letter(got) or got) if "mcq" in row["type"] else got

    def agree(self, row, a, b):
        return super().agree(row, a, b) if "mcq" in row["type"] else equations_agree(a, b)

    def correct(self, row, label):
        return label == row["answer"] if "mcq" in row["type"] else equations_agree(label, row["answer"])


def fix_fracs(s):
    parts = s.split("\\frac")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\frac"
        if sub[0] == "{":
            out += sub
        else:
            if len(sub) < 2:
                return s
            a, b = sub[0], sub[1]
            if b != "{":
                out += "{" + a + "}{" + b + "}" + sub[2:]
            else:
                out += "{" + a + "}" + b + sub[2:]
    return out


def fix_a_slash_b(s):
    if len(s.split("/")) != 2:
        return s
    a, b = s.split("/")
    try:
        a = int(a)
        b = int(b)
    except ValueError:
        return s
    if s != "{}/{}".format(a, b):
        return s
    return "\\frac{" + str(a) + "}{" + str(b) + "}"


def remove_right_units(s):
    if "\\text{ " in s:
        parts = s.split("\\text{ ")
        if len(parts) != 2:
            raise ValueError(s)
        return parts[0]
    return s


def fix_sqrt(s):
    if "\\sqrt" not in s:
        return s
    parts = s.split("\\sqrt")
    out = parts[0]
    for sub in parts[1:]:
        if sub[0] != "{":
            out += "\\sqrt{" + sub[0] + "}" + sub[1:]
        else:
            out += "\\sqrt" + sub
    return out


def norm(s):
    s = s.replace("\n", "")
    s = s.replace("\\!", "")
    s = s.replace("\\\\", "\\")
    s = s.replace("tfrac", "frac")
    s = s.replace("dfrac", "frac")
    s = s.replace("\\left", "")
    s = s.replace("\\right", "")
    s = s.replace("^{\\circ}", "")
    s = s.replace("^\\circ", "")
    s = s.replace("\\$", "")
    s = remove_right_units(s)
    s = s.replace("\\%", "")
    s = s.replace(" .", " 0.")
    s = s.replace("{.", "{0.")
    if len(s) == 0:
        return s
    if s[0] == ".":
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = fix_sqrt(s)
    s = s.replace(" ", "")
    s = fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    return fix_a_slash_b(s)


def equiv(a, b):
    try:
        return norm(a) == norm(b)
    except (ValueError, IndexError):
        return a == b


class Gsm(Task):
    name = "gsm"
    prefix = "Answer:"

    def user(self, row):
        return f"Problem: {row['question']}\nAnswer:"

    def parse(self, row, text):
        if "\n#### " in text:
            return text.split("\n#### ")[-1].strip()
        m = re.search(r"Final Answer:\s*(.+?)(?:\n|$)", text, re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else text.strip()

    def correct(self, row, label):
        return equiv(label, row["answer"])


TASKS = {t.name: t for t in (Banking77, Clinc150, Gsm, MiniCheck, TableBench, Chemistry)}
