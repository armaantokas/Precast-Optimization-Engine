import simpy
import numpy as np

def run_simulation(num_elements, moulds, curing_beds, curing_time):
    env = simpy.Environment()
    mould = simpy.Resource(env, moulds)
    curing = simpy.Resource(env, curing_beds)

    completion_times = []
    timeline = []

    def precast_process(i):
        start_time = env.now
        
        with mould.request() as req:
            yield req
            yield env.timeout(2)  # casting

            with curing.request() as c_req:
                yield c_req
                yield env.timeout(curing_time)

            yield env.timeout(1)  # demould

        completion_times.append(env.now)
        timeline.append((i, start_time, env.now))

    for i in range(num_elements):
        env.process(precast_process(i))

    env.run()

    return {
        "total_time": max(completion_times),
        "avg_cycle": np.mean(completion_times),
        "timeline": timeline
    }