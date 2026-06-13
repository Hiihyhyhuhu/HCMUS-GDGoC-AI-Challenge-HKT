import sys
from pathlib import Path
# Thêm thư mục cha (thư mục gốc) vào sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import random
import pickle
import os
from collections import deque
from tqdm import tqdm

# Import từ engine
from engine import BomberEnv, Map, Player

# BỘ REWARD SÁT THỦ (ALL-STAR)
REWARDS = {
    "WIN":                   500.0,
    "DEATH":                -150.0,
    
    "ENEMY_DIED":            40.0,    
    
    "PLANT_NEAR_ENEMY":        8.0,
    "PLANT_NEAR_BOX":          2.0,
    "PLANT_WASTE":             -5.0,
    "PLANT_NO_ESCAPE":       -20.0,

    
    "SUCCESSFUL_BOMB_ESCAPE":   12.0,  

    "ENTER_DANGER":           -20.0,
    "LOITER_IN_DANGER":        -8.0,

    "BOX_DESTROYED":           6.0,   
    "ITEM_COLLECT":            25.0,

    "APPROACH_ENEMY":          1.0,
    "APPROACH_BOX":            0.5,

    "IDLE_PENALTY":           -0.5,
    "TIME_PENALTY":           -0.05,
}

# ==========================================
# CÁC HÀM HỖ TRỢ PHÂN TÍCH MAP (BFS & LOGIC)
# ==========================================

def get_danger_zone(grid, virtual_bombs):
    """Tính toán toàn bộ các ô sẽ bị nổ dựa trên danh sách bom."""
    danger = set()
    h, w = grid.shape
    for b in virtual_bombs:
        bx, by, radius = b[0], b[1], b[2]
        danger.add((bx, by))
        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            for r in range(1, radius + 1):
                tx, ty = bx + dx * r, by + dy * r
                if not (0 <= tx < h and 0 <= ty < w): break
                if grid[tx, ty] == Map.WALL: break
                danger.add((tx, ty))
                if grid[tx, ty] == Map.BOX: break
    return danger

def has_escape_route(my_x, my_y, grid, bombs, players, agent_id):
    
    obs = {
        "map": grid,
        "bombs": bombs,
        "players": players
    }
    
    directions = [(1,0), (-1,0), (0,1), (0,-1)]
    danger_zone = set()
    radius = 1 + int(players[agent_id][4])
    danger_zone.add((my_x, my_y))
    
    for dx, dy in directions:
        for r in range(1, radius + 1):
            tx, ty = my_x + dx*r, my_y + dy*r
            if not (0 <= tx < 13 and 0 <= ty < 13): break
            if grid[tx, ty] == Map.WALL: break
            danger_zone.add((tx, ty))
            if grid[tx, ty] == Map.BOX: break

    q = deque([(my_x, my_y, 0)])
    visited = {(my_x, my_y)}
    
    while q:
        cx, cy, steps = q.popleft()
        if steps > 0 and (cx, cy) not in danger_zone:
            return True
        for dx, dy in directions:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < 13 and 0 <= ny < 13 and (nx, ny) not in visited:
                if grid[nx, ny] not in [Map.WALL, Map.BOX]:
                    visited.add((nx, ny))
                    q.append((nx, ny, steps + 1))
    return False

def is_in_danger(x, y, obs):
    grid = obs["map"]
    bombs = obs["bombs"]
    players = obs["players"]
    
    # Tạo danh sách bom ảo với timer được cập nhật nếu có nổ dây chuyền
    effective_bombs = []
    for b in bombs:
        bx, by, timer, owner = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        radius = 1 + int(players[owner][4])
        effective_bombs.append({"x": bx, "y": by, "timer": timer, "radius": radius})
        
    # Xử lý nổ dây chuyền
    for b1 in effective_bombs:
        for b2 in effective_bombs:
            if b1 != b2:
                # Nếu b2 nằm trong tầm nổ của b1
                dist_x, dist_y = abs(b1["x"] - b2["x"]), abs(b1["y"] - b2["y"])
                if (dist_x == 0 and dist_y <= b1["radius"]) or (dist_y == 0 and dist_x <= b1["radius"]):
                    # Không bị chặn bởi tường
                    blocked = False
                    if dist_x == 0:
                        step = 1 if b2["y"] > b1["y"] else -1
                        for ty in range(b1["y"] + step, b2["y"], step):
                            if grid[b1["x"], ty] in [Map.WALL, Map.BOX]: blocked = True; break
                    else:
                        step = 1 if b2["x"] > b1["x"] else -1
                        for tx in range(b1["x"] + step, b2["x"], step):
                            if grid[tx, b1["y"]] in [Map.WALL, Map.BOX]: blocked = True; break
                    
                    if not blocked:
                        b2["timer"] = min(b2["timer"], b1["timer"])

    # Tính vùng nguy hiểm thực tế
    for b in effective_bombs:
        if b["timer"] <= 4:
            if b["x"] == x and b["y"] == y: return True
            directions = [(1,0), (-1,0), (0,1), (0,-1)]
            for dx, dy in directions:
                for r in range(1, b["radius"] + 1):
                    tx, ty = b["x"] + dx*r, b["y"] + dy*r
                    if not (0 <= tx < grid.shape[0] and 0 <= ty < grid.shape[1]): break
                    if grid[tx, ty] == Map.WALL: break
                    if tx == x and ty == y: return True
                    if grid[tx, ty] == Map.BOX: break
    return False

def is_in_danger_of_own_bomb(x, y, obs, agent_id):
    """Phân biệt xem quả bom gây nguy hiểm có phải của chính mình không."""
    bombs = obs["bombs"]
    grid = obs["map"]
    players = obs["players"]
    own_virtual_bombs = [(int(b[0]), int(b[1]), 1 + int(players[int(b[3])][4])) for b in bombs if int(b[3]) == agent_id]
    return (x, y) in get_danger_zone(grid, own_virtual_bombs)

def get_nearest_box_dist(x, y, grid):
    box_coords = np.argwhere(grid == Map.BOX)
    if len(box_coords) == 0: return None
    distances = np.abs(box_coords[:, 0] - x) + np.abs(box_coords[:, 1] - y)
    return np.min(distances)

def get_nearest_enemy_dist(x, y, players, agent_id):
    min_dist = 999
    for pid, p in enumerate(players):
        if pid != agent_id and p[2]:  # Địch còn sống
            dist = abs(x - int(p[0])) + abs(y - int(p[1]))
            if dist < min_dist: min_dist = dist
    return min_dist if min_dist != 999 else None

# ==========================================
# HÀM TÍNH TOÁN REWARD CHÍNH CHỈ
# ==========================================

def calculate_custom_reward(prev_obs, curr_obs, agent_id):
    if prev_obs is None: return 0.0

    prev_me = prev_obs["players"][agent_id]
    curr_me = curr_obs["players"][agent_id]
    
    prev_x, prev_y = int(prev_me[0]), int(prev_me[1])
    curr_x, curr_y = int(curr_me[0]), int(curr_me[1])
    prev_alive, curr_alive = bool(prev_me[2]), bool(curr_me[2])
    
    reward = 0.0
    
    # 1. SINH TỬ & GIẾT ĐỊCH
    if prev_alive and not curr_alive: return REWARDS["DEATH"]
    if not curr_alive: return 0.0 
        
    prev_enemies = sum(1 for i, p in enumerate(prev_obs["players"]) if i != agent_id and p[2])
    curr_enemies = sum(1 for i, p in enumerate(curr_obs["players"]) if i != agent_id and p[2])
    
    if curr_enemies < prev_enemies:
        reward += REWARDS["ENEMY_DIED"] * (
        prev_enemies - curr_enemies
    )

    if curr_alive and curr_enemies == 0:
        reward += REWARDS["WIN"]

    # 2. XỬ LÝ NGUY HIỂM & THOÁT THÂN
    prev_danger = is_in_danger(prev_x, prev_y, prev_obs)
    curr_danger = is_in_danger(curr_x, curr_y, curr_obs)
    
    if prev_danger and not curr_danger:
        # Check xem quả bom thoát được có phải do mình đặt không
        if is_in_danger_of_own_bomb(prev_x, prev_y, prev_obs, agent_id):
            # CHỈ thưởng điểm khi tự gài bom và chạy thoát an toàn
            reward += REWARDS["SUCCESSFUL_BOMB_ESCAPE"]
        
        # ĐÃ XÓA: else: reward += REWARDS["EVADE_DANGER"]
        # Lý do: Né bom của địch là việc hiển nhiên phải làm để không nhận án phạt DEATH.

    elif not prev_danger and curr_danger:
        reward += REWARDS["ENTER_DANGER"]
    elif prev_danger and curr_danger:
        reward += REWARDS["LOITER_IN_DANGER"]

    # KHẮC PHỤC HIỆN TƯỢNG WIGGLE (Điệu nhảy rung lắc)
    if prev_x == curr_x and prev_y == curr_y:
        # Đứng im, nhưng trên bản đồ đang có bom và mình an toàn -> Đang nấp -> Tha bổng
        if not curr_danger and len(curr_obs["bombs"]) > 0:
            pass 
        # Đứng im chờ chết trong vùng nổ -> Bị trừ bằng LOITER_IN_DANGER ở trên rồi -> Không trừ thêm IDLE
        elif curr_danger:
            pass
        else:
            # Xung quanh thanh bình mà lại đứng im -> Lười biếng -> Phạt!
            reward += REWARDS["IDLE_PENALTY"]

    reward += REWARDS["TIME_PENALTY"]

    # 3. PHÁ HỘP & ĂN ITEM
    prev_boxes = np.count_nonzero(prev_obs["map"] == Map.BOX)
    curr_boxes = np.count_nonzero(curr_obs["map"] == Map.BOX)
    if curr_boxes < prev_boxes:
        reward += REWARDS["BOX_DESTROYED"] * (prev_boxes - curr_boxes)

    stepped_on_tile = prev_obs["map"][curr_x, curr_y]
    if stepped_on_tile in [Map.ITEM_RADIUS, Map.ITEM_CAPACITY]:
        reward += REWARDS["ITEM_COLLECT"]

    # 4. ĐẶT BOM
    prev_bombs_left = int(prev_me[3])
    curr_bombs_left = int(curr_me[3])
    h, w = prev_obs["map"].shape
    
    if curr_bombs_left < prev_bombs_left:
        # Nếu xuyên qua được Action Masking mà vẫn là tự sát (hiếm) -> Phạt nặng
        if not has_escape_route(curr_x, curr_y, prev_obs["map"], prev_obs["bombs"], prev_obs["players"], agent_id):
            reward += REWARDS["PLANT_NO_ESCAPE"]
        else:
            enemy_dist = get_nearest_enemy_dist(curr_x, curr_y, prev_obs["players"], agent_id)
            if enemy_dist is not None and enemy_dist <= 2:
                reward += REWARDS["PLANT_NEAR_ENEMY"]
            else:
                box_nearby = False
                for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
                    nx, ny = curr_x + dx, curr_y + dy
                    if 0 <= nx < h and 0 <= ny < w and prev_obs["map"][nx, ny] == Map.BOX:
                        box_nearby = True
                        break
                if box_nearby: reward += REWARDS["PLANT_NEAR_BOX"]
                else: reward += REWARDS["PLANT_WASTE"]

    # 5. ĐỊNH HƯỚNG SĂN MỒI
    if not curr_danger:
        prev_e_dist = get_nearest_enemy_dist(prev_x, prev_y, prev_obs["players"], agent_id)
        curr_e_dist = get_nearest_enemy_dist(curr_x, curr_y, curr_obs["players"], agent_id)
        
        if prev_e_dist is not None and curr_e_dist is not None:
            # CHỈ săn địch khi có bom trong tay, nếu hết bom thì tránh xa ra
            if int(curr_me[3]) > 0:
                if curr_e_dist < prev_e_dist: reward += REWARDS["APPROACH_ENEMY"]
                elif curr_e_dist > prev_e_dist: reward -= REWARDS["APPROACH_ENEMY"]
            else:
                if curr_e_dist < prev_e_dist: reward -= REWARDS["APPROACH_ENEMY"] # Phạt nếu lại gần tay không
            
        prev_b_dist = get_nearest_box_dist(prev_x, prev_y, prev_obs["map"])
        curr_b_dist = get_nearest_box_dist(curr_x, curr_y, curr_obs["map"])
        if prev_b_dist is not None and curr_b_dist is not None:
            if curr_b_dist < prev_b_dist: reward += REWARDS["APPROACH_BOX"]
            elif curr_b_dist > prev_b_dist: reward -= REWARDS["APPROACH_BOX"] 

    return float(reward)

# ==========================================
# CLASS AGENT
# ==========================================

class TabularQAgent:
    def __init__(self, agent_id: int, num_actions: int = 6, lr: float = 0.1, gamma: float = 0.99):
        self.agent_id = agent_id
        self.num_actions = num_actions
        self.lr = lr
        self.gamma = gamma
        self.q_table = {}
        self.epsilon = 1.0

    def extract_state(self, obs):
        grid = obs["map"]
        players = obs["players"]
        bombs = obs["bombs"]
        
        my_data = players[self.agent_id]
        my_x, my_y = int(my_data[0]), int(my_data[1])
        my_alive = bool(my_data[2])
        my_bombs_left = int(my_data[3])

        if not my_alive:
            return ("DEAD",)

        h, w = grid.shape

        # 1. TRẠNG THÁI DI CHUYỂN CƠ BẢN
        def can_move(dx, dy):
            nx, ny = my_x + dx, my_y + dy
            if not (0 <= nx < h and 0 <= ny < w): return 0
            if grid[nx, ny] in [Map.WALL, Map.BOX]: return 0
            for b in bombs:
                if int(b[0]) == nx and int(b[1]) == ny: return 0
            return 1

        move_u = can_move(-1, 0)
        move_d = can_move(1, 0)
        move_l = can_move(0, -1)
        move_r = can_move(0, 1)

        # 2. TRẠNG THÁI AN TOÀN (Lọc bom)
        danger = int(is_in_danger(my_x, my_y, obs))
        safe_u = move_u and not is_in_danger(my_x - 1, my_y, obs)
        safe_d = move_d and not is_in_danger(my_x + 1, my_y, obs)
        safe_l = move_l and not is_in_danger(my_x, my_y - 1, obs)
        safe_r = move_r and not is_in_danger(my_x, my_y + 1, obs)

        # 3. ĐỊNH HƯỚNG MỤC TIÊU (Ưu tiên Item > Box)
        target_dir = 0
        min_target_dist = 999
        for x in range(h):
            for y in range(w):
                cell = grid[x, y]
                if cell in [Map.BOX, Map.ITEM_RADIUS, Map.ITEM_CAPACITY]:
                    dist = abs(my_x - x) + abs(my_y - y)
                    
                    # Trừ hao khoảng cách để tạo "lực hút" cực mạnh với Item
                    if cell in [Map.ITEM_RADIUS, Map.ITEM_CAPACITY]:
                        dist -= 10 
                        
                    if dist < min_target_dist:
                        min_target_dist = dist
                        if x < my_x: target_dir = 1
                        elif x > my_x: target_dir = 2
                        elif y < my_y: target_dir = 3
                        else: target_dir = 4
        
        enemy_dir = 0
        min_enemy_dist = 999
        for pid, p in enumerate(players):
            if pid != self.agent_id and p[2]:
                ex, ey = int(p[0]), int(p[1])
                dist = abs(my_x - ex) + abs(my_y - ey)
                if dist < min_enemy_dist:
                    min_enemy_dist = dist
                    if ex < my_x: enemy_dir = 1
                    elif ex > my_x: enemy_dir = 2
                    elif ey < my_y: enemy_dir = 3
                    else: enemy_dir = 4

        # 4. ĐIỀU KIỆN TẤN CÔNG / FARM HỘP
        has_bomb = int(my_bombs_left > 0)
        adjacent_box = 0
        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            nx, ny = my_x + dx, my_y + dy
            if 0 <= nx < h and 0 <= ny < w and grid[nx, ny] == Map.BOX:
                adjacent_box = 1
                break

        escape_route = int(has_escape_route(my_x, my_y, grid, bombs, players, self.agent_id))

        # Tuple mới: Cực gọn, hội tụ cực nhanh
        return (
            move_u, move_d, move_l, move_r,
            safe_u, safe_d, safe_l, safe_r,
            danger,
            target_dir, enemy_dir,
            adjacent_box, has_bomb, escape_route
        )

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)
    
    def get_valid_actions(self, obs):
        state = self.extract_state(obs)

        if state == ("DEAD",):
            return [Player.STOP]

        # Giải nén trạng thái di chuyển từ hàm extract_state
        move_u = state[0]  # Muốn lên trên (row - 1)
        move_d = state[1]  # Muốn xuống dưới (row + 1)
        move_l = state[2]  # Muốn sang trái (col - 1)
        move_r = state[3]  # Muốn sang phải (col + 1)

        # Giải nén trạng thái an toàn
        safe_u = state[4]
        safe_d = state[5]
        safe_l = state[6]
        safe_r = state[7]

        danger = state[8]
        escape_route = state[13]

        valid_actions = []

        # ÁNH XẠ LẠI THEO ENGINE CỦA BTC:
        # Muốn đi LÊN TRÊN (row - 1)  -> Engine yêu cầu Player.LEFT
        # Muốn đi XUỐNG DƯỚI (row + 1) -> Engine yêu cầu Player.RIGHT
        # Muốn sang TRÁI (col - 1)    -> Engine yêu cầu Player.UP
        # Muốn sang PHẢI (col + 1)    -> Engine yêu cầu Player.DOWN

        if danger:
            if safe_u:
                valid_actions.append(Player.LEFT)    # Thực tế sẽ đi LÊN

            if safe_d:
                valid_actions.append(Player.RIGHT)   # Thực tế sẽ đi XUỐNG

            if safe_l:
                valid_actions.append(Player.UP)      # Thực tế sẽ sang TRÁI

            if safe_r:
                valid_actions.append(Player.DOWN)    # Thực tế sẽ sang PHẢI

            # Trường hợp bất khả kháng, không còn hướng nào an toàn tuyệt đối
            if len(valid_actions) == 0:
                if move_u: valid_actions.append(Player.LEFT)
                if move_d: valid_actions.append(Player.RIGHT)
                if move_l: valid_actions.append(Player.UP)
                if move_r: valid_actions.append(Player.DOWN)
        else:
            if move_u: valid_actions.append(Player.LEFT)
            if move_d: valid_actions.append(Player.RIGHT)
            if move_l: valid_actions.append(Player.UP)
            if move_r: valid_actions.append(Player.DOWN)

        if len(valid_actions) == 0:
            valid_actions.append(Player.STOP)

        my_data = obs["players"][self.agent_id]
        my_bombs_left = int(my_data[3])
        my_x, my_y = int(my_data[0]), int(my_data[1])

        # Kiểm tra xem dưới chân có bom chưa
        standing_on_bomb = any(int(b[0]) == my_x and int(b[1]) == my_y for b in obs["bombs"])

        # CHỈ cho phép đặt bom nếu dưới chân trống trải
        if my_bombs_left > 0 and escape_route and not standing_on_bomb:
            valid_actions.append(Player.PLACE_BOMB)


        return valid_actions

    def act(self, obs, epsilon=0.0):
        state = self.extract_state(obs)

        if state == ("DEAD",):
            return Player.STOP

        valid_actions = self.get_valid_actions(obs)
        

        if random.random() < epsilon:
            return random.choice(valid_actions)

        q_values = [
            self.get_q(state, a)
            for a in valid_actions
        ]

        max_q = max(q_values)

        best_actions = [
            a
            for i, a in enumerate(valid_actions)
            if q_values[i] == max_q
        ]

        return random.choice(best_actions)

    def learn(self, obs, action, reward, next_obs, done):
        state = self.extract_state(obs)
        if state == ("DEAD",): return
        
        next_state = self.extract_state(next_obs)
       
        current_q = self.get_q(state, action)
        
        if done or next_state == ("DEAD",):
            max_next_q = 0.0
        else:
            next_me = next_obs["players"][self.agent_id]
            next_x, next_y = int(next_me[0]), int(next_me[1])
            valid_next = self.get_valid_actions(next_obs)
            max_next_q = max(
                self.get_q(next_state, a)
                for a in valid_next
            )
            
        new_q = current_q + self.lr * (reward + self.gamma * max_next_q - current_q)
        self.q_table[(state, action)] = new_q

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({'q_table': self.q_table, 'epsilon': self.epsilon}, f)

    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.q_table = data['q_table']
            self.epsilon = data.get('epsilon', 0.0)