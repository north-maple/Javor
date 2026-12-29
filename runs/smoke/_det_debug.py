import numpy as np
from sweeper_rl.rl.random_map_env import RandomMapEnv

a = RandomMapEnv(seed=0)
b = RandomMapEnv(seed=0)
print("default_seed", a._default_seed, b._default_seed, "episode_seed", a._episode_seed, b._episode_seed)
print("np_random before", a.np_random is not None, b.np_random is not None)
sa = a.state; sb = b.state
print("map names", a.map_name, b.map_name)
print("size", a.width, a.height, b.width, b.height)
print("walls equal", np.array_equal(sa.walls, sb.walls), "dust equal", np.array_equal(sa.dust, sb.dust))
print("episode_seed after", a._episode_seed, b._episode_seed)
a.close(); b.close()
