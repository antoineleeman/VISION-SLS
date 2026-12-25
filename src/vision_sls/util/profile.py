import pstats


def show_func_runtimes(file):
    functions_of_interest = [
        ("SCP_OF_SLS.py", "solve"),
        ("SCP_OF_SLS.py", "solve_nominal_trajectory"),
        ("SCP_OF_SLS.py", "update_jacobian"),
        ("linearization.py", "__init__"),
        ("linearization.py", "along"),
        ("tube_cost.py", "__init__"),
        ("tube_cost.py", "quadratize"),
        ("fast_OF_SLS.py", "forward_solve"),
        ("fast_OF_SLS.py", "evaluate_dual_eta"),
        ("fast_OF_SLS.py", "backward_solve"),
        ("tube.py", "combine"),
        ("fast_OF_SLS.py", "update_tightening"),
        ("qp.py", "solve"),
        ("qp.py", "update_dynamics"),
    ]

    print("==== ==== Profile ==== ====")
    stats = pstats.Stats(file).strip_dirs().stats
    for target in functions_of_interest:
        cumulative_time = sum(stat[3] for (filename, _, name), stat in stats.items() if (filename, name) == target)
        print(f"{target[0]}({target[1]}): {cumulative_time:.6f}s")

def show_func_runtimes_SDP(file):
    show_func_runtimes(file)
