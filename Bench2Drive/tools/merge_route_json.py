import json
import glob
import argparse
import os

def merge_route_json(folder_path):
    file_paths = glob.glob(f'{folder_path}/*.json')
    merged_records = []
    driving_score = []
    success_num = 0
    for file_path in file_paths:
        if 'merged.json' in file_path: continue
        with open(file_path) as file:
            data = json.load(file)
            records = data['_checkpoint']['records']
            for rd in records:
                if rd['status'] == 'Failed - Agent crashed':
                    continue
                rd.pop('index')
                merged_records.append(rd)
                driving_score.append(rd['scores']['score_composed'])
                if rd['status']=='Completed' or rd['status']=='Perfect':
                    success_flag = True
                    for k,v in rd['infractions'].items():
                        if len(v)>0 and k != 'min_speed_infractions':
                            success_flag = False
                            break
                    if success_flag:
                        success_num += 1
                        print(rd['route_id'])
    if len(merged_records) != 220:
        print(f"-----------------------Warning: there are {len(merged_records)} routes in your json, which does not equal to 220. All metrics (Driving Score, Success Rate, Ability) are inaccurate!!!")
    merged_records = sorted(merged_records, key=lambda d: d['route_id'], reverse=True)
    _checkpoint = {
        "records": merged_records
    }

    merged_data = {
        "_checkpoint": _checkpoint,
        "driving score": sum(driving_score) /  len(driving_score),
        "success rate": success_num /  len(driving_score),
        "eval num": len(driving_score),
    }

    out_path = os.path.join(folder_path, 'merged.json')
    with open(out_path, 'w') as file:
        json.dump(merged_data, file, indent=4)

    print(f"Driving score: {merged_data['driving score']:.4f}")
    print(f"Success rate: {merged_data['success rate']:.4f} ({success_num}/{len(driving_score)})")
    print(f"Eval num: {merged_data['eval num']}")

if __name__ == '__main__':
    import glob
    parser = argparse.ArgumentParser(description='Merge route result JSON files into merged.json and compute driving score.')
    parser.add_argument('-f', '--folder', help='Folder containing *_res.json files (e.g. eval_results/Bench2Drive/simlingo/bench2drive/1/res)', default='eval_results/Bench2Drive/simlingo/bench2drive/1/res')
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"Error: folder does not exist: {os.path.abspath(args.folder)}")
        print("Usage: python merge_route_json.py -f <path/to/res_folder>")
        exit(1)
    merge_route_json(args.folder)
    print(f"Wrote {os.path.join(args.folder, 'merged.json')}")
