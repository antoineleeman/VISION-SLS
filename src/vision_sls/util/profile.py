import pstats

def show_func_runtimes(file, suffix=""):
    scp, fast = f"SCP_OF_SLS{suffix}.py", f"fast_OF_SLS{suffix}.py"
    functions_of_interest = [
        (scp, "solve"),
        (fast, "forward_solve"),
        (fast, "evaluate_dual_eta"),
        (fast, "backward_solve"),
        (fast, "assemble_output_feedback_matrices"),
        (fast, "update_tightening"),
        (fast, "initialize_tube_cost_fun"),
        (scp, "initialize_jacobian_Function"),
        (scp, "initialize_tube_cost_quadratization"),
        (scp, "solve_nominal_trajectory"),
        (scp, "update_jacobian"),
        (scp, "update_traj_cost_wrt_tube"),
        ("qp.py", "solve"),
        ("qp.py", "update_dynamics"),
    ]

    print("==== ==== Profile ==== ====")
    stats = pstats.Stats(file).strip_dirs().stats
    for target in functions_of_interest:
        cumulative_time = sum(stat[3] for (filename, _, name), stat in stats.items() if (filename, name) == target)
        print(f"{target[0]}({target[1]}): {cumulative_time:.6f}s")

def show_func_runtimes_SDP(file):
    show_func_runtimes(file, suffix="_SDP")
