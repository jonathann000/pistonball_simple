from pettingzoo.butterfly import pistonball_v6

def make_env(render=False):
    return pistonball_v6.env(
        n_pistons=20,
        continuous=True,
        render_mode="human" if render else None
    )
