import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

# 常数
SPACE_CHESS = 0
BLACK_CHESS = 1
WHITE_CHESS = 2

# 超参
BATCH_SIZE = 128
EPOCHS = 10
LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class BoardNet(nn.Module):
    """五子棋价值网络"""
    def __init__(self):
        super().__init__()
        # 初始卷积层
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels=2, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.BatchNorm2d(64)
        )
        
        # 残差块组
        self.res_blocks = nn.Sequential(
            self._make_residual_block(64, 64),
            self._make_residual_block(64, 128),
            self._make_residual_block(128, 128),
            self._make_residual_block(128, 256)
        )
        
        # 全局平均池化和分类器
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def _make_residual_block(self, in_channels, out_channels):
        """创建残差块"""
        if in_channels != out_channels:
            # 通道数不匹配时使用1x1卷积调整
            shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=2),
                nn.BatchNorm2d(out_channels)
            )
            conv_block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            # 通道数匹配时直接连接
            shortcut = nn.Identity()
            conv_block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels)
            )
        
        return ResidualBlock(conv_block, shortcut)

    def forward(self, x):
        x = self.initial_conv(x)
        x = self.res_blocks(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def train_model(self, training_data, epochs=5):
        """训练模型"""
        optimizer = optim.Adam(self.parameters(), lr=LR)
        criterion = nn.MSELoss()
        
        # 准备数据
        states = torch.stack([data[0] for data in training_data])
        rewards = torch.stack([data[1] for data in training_data])

        dataset = torch.utils.data.TensorDataset(
            states,
            rewards
        )
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        self.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_states, batch_rewards in dataloader:
                batch_states = batch_states.to(DEVICE)
                batch_rewards = batch_rewards.to(DEVICE)
                
                optimizer.zero_grad()
                predictions = self(batch_states).squeeze()
                loss = criterion(predictions, batch_rewards)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")

class ResidualBlock(nn.Module):
    """残差块实现"""
    def __init__(self, conv_block, shortcut):
        super().__init__()
        self.conv_block = conv_block
        self.shortcut = shortcut
        self.relu = nn.ReLU(True)
    
    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv_block(x)
        out += residual
        out = self.relu(out)
        return out

class GomokuBoard:
    """五子棋棋盘"""
    def __init__(self, size, win_num, device):
        self.device = device
        self.size = size
        self.win_num = win_num
        self.board = torch.zeros((size, size), dtype=torch.float32, device=device)
        self.current_player = 1

    def reset(self):
        """重置棋盘"""
        self.board.zero_()
        self.current_player = 1

    def get_state(self):
        """获取当前状态"""
        # 2个通道：黑棋、白棋
        black = (self.board == BLACK_CHESS).float()    # 黑棋
        white = (self.board == WHITE_CHESS).float()    # 白棋
        return torch.stack([black, white], dim=0)

    def is_valid_move(self, x, y):
        """检查移动是否有效"""
        return (0 <= x < self.size and 0 <= y < self.size) and self.board[x, y] == 0

    def make_move(self, x, y):
        """落子"""
        if not self.is_valid_move(x, y):
            return False, None

        self.board[x, y] = self.current_player
        game_over = self.check_winner(x, y)
        winner = self.current_player if game_over else None
        self.current_player = 3 - self.current_player  # 切换玩家
        return True, winner

    def check_winner(self, x, y):
        """检查是否有玩家获胜"""
        player = self.board[x, y]
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        
        for dx, dy in directions:
            count = 1
            # 正向检查
            nx, ny = x + dx, y + dy
            while (0 <= nx < self.size and 0 <= ny < self.size and 
                   self.board[nx, ny] == player):
                count += 1
                nx += dx
                ny += dy
            # 反向检查
            nx, ny = x - dx, y - dy
            while (0 <= nx < self.size and 0 <= ny < self.size and 
                   self.board[nx, ny] == player):
                count += 1
                nx -= dx
                ny -= dy
            if count >= self.win_num:
                return True
        return False

    def get_valid_actions(self, steps):
        """获取所有有效动作"""        
        # 剪枝，只获取self.board中心steps * steps这个矩阵的有效动作
        empty_positions = (self.board == 0).nonzero()
        if steps >= self.size:
            return [(pos[0].item(), pos[1].item()) for pos in empty_positions]

        center_start = (self.size - steps) // 2
        center_end = center_start + steps
        return [
            (pos[0].item(), pos[1].item()) for pos in empty_positions 
            if center_start <= pos[0].item() < center_end and center_start <= pos[1].item() < center_end
        ]

class GomokuAI:
    """五子棋AI"""
    def __init__(self, board: GomokuBoard, model=None):
        self.board = board
        if model is not None:
            self.model = model.to(DEVICE)
        else:
            self.model = BoardNet().to(DEVICE)
        # 黑棋获胜奖励
        self.black_winner_reward = 1.0
        # 白棋获胜奖励
        self.white_winner_reward = 0.0
        # 平局奖励
        self.draw_reward = 0.5

    def select_best_action(self, actions):
        """使用模型选择最优动作"""
        # 获取当前状态
        current_state = self.board.get_state()
        player_channel = self.board.current_player - 1
        self.model.eval()
        with torch.no_grad():
            batch_size = len(actions)
            next_states = torch.empty((batch_size, 2, self.board.size, self.board.size), 
                                 dtype=torch.float32, device=DEVICE)

            for i, action in enumerate(actions):
                # 模拟落子后的状态
                x, y = action

                # 赋值当前状态
                next_states[i].copy_(current_state)

                # 行动后状态
                next_states[i, player_channel, x, y] = 1

            # 批量评估所有动作的价值
            values = self.model(next_states).squeeze()

            # 选择价值最高的动作
            best_idx = torch.argmax(values).item()
            return next_states[best_idx], actions[best_idx]

    def explore(self, game_idx, valid_actions):
        """动作探索"""
        # 获取探索度
        epsilon = self.get_dynamic_epsilon(game_idx)
        if random.random() < epsilon:
            # 获取当前状态
            current_state = self.board.get_state()
            player_channel = self.board.current_player - 1
            # 随机探索
            random_action = random.choice(valid_actions)
            x, y = random_action
            current_state[player_channel, x, y] = 1
            return current_state, random_action

        # 选择当下最优解
        return self.select_best_action(valid_actions)

    def self_play(self, num_steps, num_games=10):
        """AI自我对弈生成训练数据"""
        training_data = []
        
        for game_idx in range(num_steps * num_games + 1, num_steps * num_games + num_games + 1):
            self.board.reset()
            game_history = []

            steps = 0
            start_time = time.time()
            while True:
                steps += 1
                # 获取合法动作
                # s = time.time()
                valid_actions = self.board.get_valid_actions(steps)
                # print('动作获取耗时： %.2f 秒' % (time.time() - s))
                if not valid_actions:
                    print('平局', end=' ')
                    self.collect_training_data(training_data, game_history, self.draw_reward)
                    break
                
                # 探索
                # s = time.time()
                state, action = self.explore(game_idx, valid_actions)
                # print('动作选择耗时：%.2f 秒' % (time.time() - s))
                x, y = action
                
                # 记录当前状态
                game_history.append((state, action))

                # 执行动作
                success, winner = self.board.make_move(x, y)
                if not success:
                    print('落子失败')
                    continue

                # 游戏继续
                if winner is None:
                    continue

                # 游戏结束
                if winner == 1:
                    print('黑棋获胜', end='，')
                    self.collect_training_data(training_data, game_history, self.black_winner_reward)
                else:
                    print('白棋获胜', end='，')
                    self.collect_training_data(training_data, game_history, self.white_winner_reward)
                break
            cost = time.time() - start_time
            print(f'第{game_idx}局游戏结束，耗时{cost:.2f}秒')
        return training_data

    def get_dynamic_epsilon(self, game_idx, scale=100, min_epsilon=0.01, max_epsilon=1):
        """根据游戏进度动态调整探索度"""
        return min(max_epsilon, max(min_epsilon, 1 / (game_idx / scale)))

    def collect_training_data(self, training_data, game_history, reward):
        """收集训练数据"""
        reward_tensor = torch.tensor(reward)
        # 为所有历史状态分配奖励
        for history_state, history_action in game_history:
            # 此处traning_data中都是新建的tensor，没有进行tensor复用，可能会有比较大的tensor创建与销毁开销
            training_data.append((history_state, reward_tensor))

            # 数据增强，此处没有进行数据去重，不知道去重后会不会造成不公平的现象

            # 水平翻转
            flipped_h = history_state.flip(dims=[2])  # 对宽度维度操作
            training_data.append((flipped_h, reward_tensor))

            # 垂直翻转
            flipped_v = history_state.flip(dims=[1])  # 对高度维度操作
            training_data.append((flipped_v, reward_tensor))

            # 主对角线翻转
            transposed = history_state.transpose(1, 2)  # 转置
            training_data.append((transposed, reward_tensor))

            # 副对角线翻转
            anti_transposed = history_state.flip(dims=[1, 2]).transpose(1, 2)
            training_data.append((anti_transposed, reward_tensor))

            # 顺时针旋转90度
            rotated_90 = history_state.rot90(k=1, dims=[1, 2])
            training_data.append((rotated_90, reward_tensor))

            # 顺时针旋转180度
            rotated_180 = history_state.rot90(k=2, dims=[1, 2])
            training_data.append((rotated_180, reward_tensor))

            # 顺时针旋转270度
            rotated_270 = history_state.rot90(k=3, dims=[1, 2])
            training_data.append((rotated_270, reward_tensor))
        return training_data

def train_model(model, training_data, epochs=5):
    """训练模型"""
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    # 准备数据
    states = torch.stack([data[0] for data in training_data])
    rewards = torch.stack([data[1] for data in training_data])

    dataset = torch.utils.data.TensorDataset(
        states,
        rewards
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        start = time.time()
        for batch_states, batch_rewards in dataloader:
            batch_states = batch_states.to(DEVICE)
            batch_rewards = batch_rewards.to(DEVICE)
            
            optimizer.zero_grad()
            predictions = model(batch_states).squeeze()
            loss = criterion(predictions, batch_rewards)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, loss: {total_loss/len(dataloader):.4f}, cost: {time.time() - start:.2f}s")

# 使用示例
if __name__ == "__main__":
    # 创建棋盘
    board = GomokuBoard(15, 5, DEVICE)
    # 创建AI
    ai = GomokuAI(board)
    steps = 10000
    for i in range(steps):
        # 自我对弈生成数据并训练
        print("开始自我对弈...")
        training_data = ai.self_play(i, num_games=10)
        print(f"生成了 {len(training_data)} 个训练样本")
        # 训练模型
        print("开始训练模型...")
        ai.model.train_model(training_data, epochs=5)
        # 训练数据保存
        if i > 1000:
            filename = f"train_data_step_{i}.json"
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(ai.model.buffers, f, ensure_ascii=False, indent=4)
        # 保存模型
        # torch.save(ai.model.state_dict(), f'model/gomoku_ai_step_{i + 1}.pth')
        # print(f"模型已保存为 gomoku_ai_step_{i + 1}.pth")
        torch.save(ai.model.state_dict(), f'model/gomoku_ai.pth')
