from tiles import build_problem

from augurl.rl.env import AugurlEnv

problem = build_problem()
with AugurlEnv(problem, scoring="every_step", reward_scale="static") as env:
    observation, _ = env.reset(seed=42)
    for name, values in observation.items():
        print(name, values.shape)
    print("Starting mask", observation["action_mask"].astype(int).tolist())

    middle = env.actions.index(("set_layers", 1))
    observation, first_reward, done, _truncated, _info = env.step(middle)
    assert not done
    print("Reward for clearing the middle tile", format(first_reward, ".6g"))
    print("Mask after clearing it", observation["action_mask"].astype(int).tolist())

    right = env.actions.index(("set_layers", 2))
    _, last_reward, done, truncated, _ = env.step(right)
    assert done and not truncated
    reward_sum = first_reward + last_reward
    gain = problem.score(env.plan).objective - problem.initial_score.objective
    scaled_gain = gain / problem.reward_scale
    print("Sum of both rewards", format(reward_sum, ".6g"))
    print("Plan gain divided by the scale", format(scaled_gain, ".6g"))
    print("Equal to nine decimal places?", round(reward_sum, 9) == round(scaled_gain, 9))
