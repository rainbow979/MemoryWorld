import glob
import gzip
import json
import multiprocessing
import os
import os.path as osp

import tqdm

import habitat
import habitat_sim
from habitat.datasets.pointnav.pointnav_generator import *
import time
from habitat.core.simulator import ShortestPathPoint
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from habitat.utils.geometry_utils import quaternion_to_list
from habitat.tasks.nav.nav import NavigationEpisode, NavigationGoal

from PIL import Image
try:
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
except ImportError:
    pass 
try:
    from habitat_sim.errors import GreedyFollowerError
except ImportError:
    GreedyFollower = BaseException

import pickle
from omegaconf import DictConfig, OmegaConf
import json

import imageio

num_episodes_per_scene = int(100)
ISLAND_RADIUS_LIMIT = 1.5

import random
import numpy as np

IS_TURN=False
DEBUG=False
RANDOM=False

import quaternion

def _create_episode(
    episode_id: Union[int, str],
    scene_id: str,
    start_position: List[float],
    start_rotation: List[float],
    target_position: List[float],
    shortest_paths: Optional[List[List[ShortestPathPoint]]] = None,
    radius: Optional[float] = None,
    info: Optional[Dict[str, float]] = None,
) -> Optional[NavigationEpisode]:
    goals = [NavigationGoal(position=target_position, radius=radius)]
    return NavigationEpisode(
        episode_id=str(episode_id),
        goals=goals,
        scene_id=scene_id,
        start_position=start_position,
        start_rotation=start_rotation,
        shortest_paths=shortest_paths,
        info=info,
    )

def get_matrix_transformation(A, B):
    return np.linalg.inv(A) @ B


class RandomFollower:
    def __init__(self):
        pass

    def get_next_action(self, goal_position) -> HabitatSimActions:
        # Randomly choose an action
        action = random.choices([
            HabitatSimActions.move_forward,
            HabitatSimActions.turn_left,
            HabitatSimActions.turn_right,
            # HabitatSimActions.stop
        ], weights=[2, 2, 1], k=1)[0]
        return action


def get_action_shortest_path(
    sim: "HabitatSim",
    source_position: List[float],
    source_rotation: List[float],
    goal_position: List[float],
    success_distance: float = 0.05,
    max_episode_steps: int = 400,
    turn_flag=False,
) -> List[ShortestPathPoint]:
    sim.reset()
    sim.set_agent_state(source_position, source_rotation)
    img_list = []
    img_list.append(sim.render('rgb'))
    if not RANDOM:
        follower = ShortestPathFollower(sim, success_distance, False)
    else:
        follower = RandomFollower()
        max_episode_steps = 200
    shortest_path = []
    step_count = 0
    action = follower.get_next_action(goal_position)
    save_data_episode = {
        'path': [],
        'agent_rotation': [],
        'rgb': [],
        'depth': [],
        'camera_pose': [],
        'camera_rotation': [],
        'action': [],
    }
    turn_count = 150
    prev_pose = None
    prev_rotation = None
    if random.random() < 0.5:
        turn_action = HabitatSimActions.turn_right
    else:
        turn_action = HabitatSimActions.turn_left
    while (
        action is not HabitatSimActions.stop and step_count < max_episode_steps
    ):
        
        if turn_flag and step_count < turn_count:
            action = turn_action
        state = sim.get_agent_state()
        shortest_path.append(
            ShortestPathPoint(
                state.position.tolist(),
                quaternion_to_list(state.rotation),
                action,
            )
        )
        save_data_episode['path'].append(state.position.tolist())
        save_data_episode['agent_rotation'].append(state.rotation)
        save_data_episode['action'].append(action)
        save_data_episode['rgb'].append(sim.render('rgb'))
        save_data_episode['depth'].append(sim.render('depth'))
        save_data_episode['camera_pose'].append(state.sensor_states['rgb'].position.tolist())
        save_data_episode['camera_rotation'].append(state.sensor_states['rgb'].rotation)
        curr_rotation = quaternion.as_float_array(state.rotation)
        curr_pose = state.position
        curr_T = quaternion.as_rotation_matrix(state.rotation)
        prev_pose = curr_pose
        prev_rotation = curr_rotation
        prev_T = curr_T
        sim.step(action)
        prev_action = action
        step_count += 1
        action = follower.get_next_action(goal_position)
        if IS_TURN and step_count > turn_count:
            break
    succ = True
    if step_count == max_episode_steps:
        succ = False
    return shortest_path, img_list, save_data_episode


def generate_pointnav_episode(
    sim: "HabitatSim",
    num_episodes: int = -1,
    is_gen_shortest_path: bool = True,
    shortest_path_success_distance: float = 0.2,
    shortest_path_max_steps: int = 500,
    closest_dist_limit: float = 1,
    furthest_dist_limit: float = 30,
    geodesic_to_euclid_min_ratio: float = 1.1,
    number_retries_per_target: int = 10,
) -> Generator[NavigationEpisode, None, None]:
    r"""Generator function that generates PointGoal navigation episodes.

    An episode is trivial if there is an obstacle-free, straight line between
    the start and goal positions. A good measure of the navigation
    complexity of an episode is the ratio of
    geodesic shortest path position to Euclidean distance between start and
    goal positions to the corresponding Euclidean distance.
    If the ratio is nearly 1, it indicates there are few obstacles, and the
    episode is easy; if the ratio is larger than 1, the
    episode is difficult because strategic navigation is required.
    To keep the navigation complexity of the precomputed episodes reasonably
    high, we perform aggressive rejection sampling for episodes with the above
    ratio falling in the range [1, 1.1].
    Following this, there is a significant decrease in the number of
    straight-line episodes.


    :param sim: simulator with loaded scene for generation.
    :param num_episodes: number of episodes needed to generate
    :param is_gen_shortest_path: option to generate shortest paths
    :param shortest_path_success_distance: success distance when agent should
    stop during shortest path generation
    :param shortest_path_max_steps maximum number of steps shortest path
    expected to be
    :param closest_dist_limit episode geodesic distance lowest limit
    :param furthest_dist_limit episode geodesic distance highest limit
    :param geodesic_to_euclid_min_ratio geodesic shortest path to Euclid
    distance ratio upper limit till aggressive sampling is applied.
    :return: navigation episode that satisfy specified distribution for
    currently loaded into simulator scene.
    """
    episode_count = 0
    save_data = []
    while episode_count < num_episodes or num_episodes < 0:
        target_position = sim.sample_navigable_point()

        if sim.island_radius(target_position) < ISLAND_RADIUS_LIMIT:
            continue

        for _retry in range(number_retries_per_target):
            source_position = sim.sample_navigable_point()

            is_compatible, dist = is_compatible_episode(
                source_position,
                target_position,
                sim,
                near_dist=closest_dist_limit,
                far_dist=furthest_dist_limit,
                geodesic_to_euclid_ratio=geodesic_to_euclid_min_ratio,
            )
            if is_compatible:
                break
        if is_compatible:
            angle = np.random.uniform(0, 2 * np.pi)
            source_rotation = [0.0, np.sin(angle / 2), 0, np.cos(angle / 2)]

            shortest_paths = None
            if is_gen_shortest_path:
                try:
                    shortest_paths, img_list, save_data_episode = get_action_shortest_path(
                        sim,
                        source_position=source_position,
                        source_rotation=source_rotation,
                        goal_position=target_position,
                        success_distance=shortest_path_success_distance,
                        max_episode_steps=shortest_path_max_steps,
                        turn_flag=False,
                    )
                    if len(shortest_paths) < 40:
                        continue
                # Throws an error when it can't find a path
                except GreedyFollowerError:
                    continue
                except:
                    continue
            episode_count += 1
            yield save_data_episode

from habitat.config.default import get_agent_config

def _save_data_fn(data):
    data, home_path, scene_id = data
    i, episode = data
    os.makedirs(f'{home_path}/{scene_id}/{i}', exist_ok=True)
    output_video_path = f'{home_path}/{scene_id}/{i}/video.mp4'
    fps = 4
    with imageio.get_writer(output_video_path, fps=fps) as writer:
        for j, image in enumerate(episode['rgb']):
            writer.append_data(image.astype(np.uint8))
    depths = np.stack(episode['depth'], axis=0)
    np.savez_compressed(f'{home_path}/{scene_id}/{i}/depths.npz', depth=depths.astype(np.float16))
    episode.pop('rgb')
    episode.pop('depth')
    with open(f'{home_path}/{scene_id}/{i}/episode.pkl', 'wb') as f:
        pickle.dump(episode, f)

def save_data_func(data, path, home_path, multi=False):
    scene_id = os.path.basename(path).split('.basis')[0]
    
    if not multi:
        try:
            print(f'Loaded {len(data)} episodes')
            for i, episode in enumerate(data):
                os.makedirs(f'{home_path}/{scene_id}/{i}', exist_ok=True)
                for j, image in enumerate(episode['rgb']):
                    image = Image.fromarray(image)
                    image.save(f'{home_path}/{scene_id}/{i}/rgb_{j}.png')
                for j, image in enumerate(episode['depth']):
                    np.save(f'{home_path}/{scene_id}/{i}/depth_{j}.npy', image)
                episode.pop('rgb')
                episode.pop('depth')
                with open(f'{home_path}/{scene_id}/{i}/episode.pkl', 'wb') as f:
                    pickle.dump(episode, f)
        except Exception as e:
            print(f'Error in {path}: {e}')
            return None
    else:
        print('multi process')
        data = list(enumerate(data))
        total_length = len(data)
        data = zip(data, [home_path] * len(data), [scene_id] * len(data))
        with multiprocessing.Pool(16) as pool, tqdm.tqdm(total=total_length) as pbar:
            for _ in pool.imap_unordered(_save_data_fn, data):
                pbar.update()


def _generate_fn(scene, home_path='', multi=False, smooth=False):
    scene_key = osp.splitext(osp.basename(scene))[0]
    scene_path = f'{scene_key}.pkl'
    scene_id = os.path.basename(scene_path).split('.basis')[0]
    
    if os.path.exists(f'{home_path}/{scene_id}'):
        print(f'{home_path}/{scene_id}')
        return
    cfg_path = "./habitat-lab/habitat-lab/habitat/config/benchmark/nav/pointnav/pointnav_hm3d.yaml"
    cfg = habitat.get_config(cfg_path)
    H = 512
    W = 512
    
    if habitat_sim.__version__ == "0.2.1":
        cfg.defrost()
        cfg.SIMULATOR.SCENE = scene
        cfg.SIMULATOR.AGENT_0.SENSORS = ['RGB_SENSOR', 'DEPTH_SENSOR']
        cfg.freeze()
        sim = habitat.sims.make_sim("Sim-v0", config=cfg.SIMULATOR)
    else:
        OmegaConf.set_readonly(cfg, False)
        cfg.habitat.simulator.scene = scene
        agent_config = get_agent_config(sim_config=cfg.habitat.simulator)
        agent_config.sim_sensors.rgb_sensor.width = W
        agent_config.sim_sensors.rgb_sensor.height = H
        agent_config.sim_sensors.depth_sensor.width = W
        agent_config.sim_sensors.depth_sensor.height = H
        sim = habitat.sims.make_sim("Sim-v0", config=cfg.habitat.simulator)
    start_time = time.time()
    episodes = list(
        generate_pointnav_episode(
            sim, num_episodes_per_scene, is_gen_shortest_path=True, shortest_path_max_steps=400,
        )
    )
    print(time.time() - start_time)
    total_length = 0
    for episode in episodes:
        total_length += len(episode['path'])
    print(total_length / num_episodes_per_scene)
    save_path = './data'
    scene_key = osp.splitext(osp.basename(scene))[0]

    if not DEBUG:
        save_data_func(episodes, f'{save_path}/{scene_key}.pkl', home_path, multi)
    del episodes

import sys

if __name__ == '__main__':
    flag = 'train'
    # hm3d scene path
    hm_path = None
    idx = sys.argv[1]
    smooth = True
    home_path = f'data'
    print(home_path)
    start_time = time.time()
    if not os.path.exists(home_path):
        os.makedirs(home_path)
    scenes = glob.glob(f"{hm_path}/*/*.basis.glb", recursive=True)

    sorted(scenes)
    print(len(scenes))
    scenes = scenes

    for i, scene in enumerate(scenes):
        print(i, scene, time.time() - start_time)
        _generate_fn(scene, home_path, multi=True, smooth=smooth)
