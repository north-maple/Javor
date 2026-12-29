import importlib.util, sys
sys.path.insert(0, '.')
spec = importlib.util.spec_from_file_location('gen', 'scripts/generalization.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for model in ['runs/dqn/final_model.zip', 'runs/dqn_random2/final_model.zip', 'runs/dqn_random/final_model.zip']:
    try:
        row = m.run_config('dqn', model, width=10, height=8, dust=0.15, speed=1, seeds=[0, 1, 2, 3, 4])
        print(model, 'return=%.2f clean=%.1f%% coll=%.2f' % (row['return'], row['clean'] * 100, row['collisions']))
    except Exception as exc:
        print(model, 'ERR', exc)
