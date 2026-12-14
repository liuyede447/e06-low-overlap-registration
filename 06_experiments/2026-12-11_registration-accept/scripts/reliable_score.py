"""The trust score of the method from its seven inputs."""
INPUTS = ("lbij", "lov10", "free", "lead", "agree", "back", "lcells")


def trust(v, rule):
    """Log-odds that the pose is correct under a frozen logistic model {inputs, mean, std, weights, intercept}."""
    return sum(w * (v[k] - m) / s for k, m, s, w in zip(rule["inputs"], rule["mean"], rule["std"], rule["weights"])) + rule["intercept"]
