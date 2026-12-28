import json
import os


class Agent:
    def __init__(self, student, router, trainer, out):
        self.student = student
        self.router = router
        self.trainer = trainer
        self.out = out
        self.rows = []

    def run(self, stream):
        i = 0
        while i < len(stream):
            win = stream[i:i + self.trainer.window()]
            for inst, (text, sig) in zip(win, self.prefetch(win)):
                trained = self.step(i, inst, text, sig)
                i += 1
                if i % 50 == 0:
                    self.save()
                if trained:
                    # the student changed, so regenerate the rest of the window
                    break
        self.save()

    def prefetch(self, win):
        prompts = [self.student.prompt(x["msgs"]) for x in win]
        out = []
        for p, c in zip(prompts, self.student.generate(prompts), strict=True):
            text = self.student.text(c)
            sig = self.student.feature(p, text) if self.router.needs == "feature" else self.student.confidence(p, c)
            out.append((text, sig))
        return out

    def step(self, i, inst, text, sig):
        task, row, answer = inst["task"], inst["row"], inst["teacher"]
        call = self.router.decide(sig)
        # note: this may trigger a training step before the router is updated
        trained = call and self.trainer.add(inst, text)
        t_label, s_label = task.extract(row, answer), task.extract(row, text)
        agrees = bool(task.agree(row, t_label, s_label))
        served, label = (answer, t_label) if call else (text, s_label)
        self.rows.append({
            "index": i,
            "id": inst["id"],
            "task": task.name,
            "route": "teacher" if call else "student",
            "teacher_out": answer if call else None,
            "student_out": text,
            "teacher_label": t_label if call else None,
            "student_label": s_label,
            "gold": row["answer"],
            "student_agrees": agrees,
            "served_agrees": bool(task.agree(row, t_label, label)),
            "correct": bool(task.correct(row, label)),
        })
        self.router.update(sig, call, agrees)
        return trained

    def save(self):
        with open(os.path.join(self.out, "predictions.json"), "w", encoding="utf-8") as f:
            json.dump({"predictions": self.rows}, f, indent=2, ensure_ascii=False)
