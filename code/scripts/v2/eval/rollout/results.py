"""Episode counts shared by single-trial and whole-task evaluation units."""


def validate_counts(successes, trials):
    if type(successes) is not int or type(trials) is not int or trials < 1 or not 0 <= successes <= trials:
        raise ValueError("Invalid successes/trials: expected integers with 0 <= successes <= trials and trials > 0")


def totals(records):
    successes = trials = 0
    for record in records:
        if "episode_error" in record and record.get("error_phase") != "execution":
            continue
        won, played = (int(record["success"]), 1) if "success" in record else (record["successes"], record["trials"])
        successes += won
        trials += played
    return {"successes": successes, "trials": trials, "success_rate": successes / trials if trials else None}


def summarize_counts(records, group_key, task_key=None):
    grouped = {}
    for record in records:
        grouped.setdefault(record[group_key], []).append(record)
    groups = {}
    for name, rows in sorted(grouped.items()):
        group = groups[name] = totals(rows)
        if task_key:
            tasks = {}
            for row in rows:
                tasks.setdefault(row[task_key], []).append(row)
            group["tasks"] = [{task_key: task, **totals(items)} for task, items in sorted(tasks.items())]
    return {**totals(groups.values()), "groups": groups}
