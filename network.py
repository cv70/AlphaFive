import time
import torch
import torch.nn as nn
import torch.optim as optim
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
    """五子棋价值网络：输出黑棋胜率估计。"""

    def __init__(self):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels=2, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.BatchNorm2d(64),
        )

        self.res_blocks = nn.Sequential(
            self._make_residual_block(64, 64),
            self._make_residual_block(64, 128),
            self._make_residual_block(128, 128),
            self._make_residual_block(128, 256),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(True),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def _make_residual_block(self, in_channels, out_channels):
        """创建残差块。"""
        if in_channels != out_channels:
            shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=2),
                nn.BatchNorm2d(out_channels),
            )
            conv_block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            shortcut = nn.Identity()
            conv_block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
            )

        return ResidualBlock(conv_block, shortcut)

    def forward(self, x):
        x = self.initial_conv(x)
        x = self.res_blocks(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def train_model(self, training_data, epochs=5):
        """训练模型。"""
        train_model(self, training_data, epochs)


class ResidualBlock(nn.Module):
    """残差块实现。"""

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
    """五子棋棋盘。"""

    def __init__(self, size, win_num, device):
        self.device = device
        self.size = size
        self.win_num = win_num
        self.board = torch.zeros((size, size), dtype=torch.float32, device=device)
        self.current_player = BLACK_CHESS

    def reset(self):
        """重置棋盘。"""
        self.board.zero_()
        self.current_player = BLACK_CHESS

    def get_state(self):
        """获取当前状态，2 个通道分别表示黑棋和白棋。"""
        black = (self.board == BLACK_CHESS).float()
        white = (self.board == WHITE_CHESS).float()
        return torch.stack([black, white], dim=0)

    def is_valid_move(self, x, y):
        """检查移动是否有效。"""
        return (0 <= x < self.size and 0 <= y < self.size) and self.board[x, y] == SPACE_CHESS

    def make_move(self, x, y):
        """落子，返回 (是否成功, 胜者)。"""
        if not self.is_valid_move(x, y):
            return False, None

        self.board[x, y] = self.current_player
        game_over = self.check_winner(x, y)
        winner = self.current_player if game_over else None
        self.current_player = BLACK_CHESS + WHITE_CHESS - self.current_player
        return True, winner

    def check_winner(self, x, y):
        """检查最后一步是否形成五连。"""
        player = self.board[x, y]
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for dx, dy in directions:
            count = 1
            nx, ny = x + dx, y + dy
            while 0 <= nx < self.size and 0 <= ny < self.size and self.board[nx, ny] == player:
                count += 1
                nx += dx
                ny += dy
            nx, ny = x - dx, y - dy
            while 0 <= nx < self.size and 0 <= ny < self.size and self.board[nx, ny] == player:
                count += 1
                nx -= dx
                ny -= dy
            if count >= self.win_num:
                return True
        return False

    def get_valid_actions(self, steps=None):
        """获取所有有效动作。优先返回已有棋子附近的空位，减少搜索分支。"""
        empty_positions = (self.board == SPACE_CHESS).nonzero()
        if len(empty_positions) == self.size * self.size:
            center = self.size // 2
            return [(center, center)]

        actions = self.get_neighbor_actions(radius=2)
        if actions:
            return actions
        return [(pos[0].item(), pos[1].item()) for pos in empty_positions]

    def get_neighbor_actions(self, radius=2):
        """返回棋子周围 radius 格内的空位。"""
        stones = (self.board != SPACE_CHESS).nonzero()
        candidates = set()
        for stone in stones:
            x, y = stone[0].item(), stone[1].item()
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    nx, ny = x + dx, y + dy
                    if self.is_valid_move(nx, ny):
                        candidates.add((nx, ny))
        return sorted(candidates)

    def is_full(self):
        return not bool((self.board == SPACE_CHESS).any().item())


class GomokuAI:
    """五子棋 AI：优先使用规则搜索；可选价值网络作为辅助评估。"""

    WIN_SCORE = 10_000_000
    PATTERN_SCORE = {
        0: 0,
        1: 2,
        2: 20,
        3: 300,
        4: 20_000,
        5: WIN_SCORE,
    }

    def __init__(self, board: GomokuBoard, model=None, search_depth=2, candidate_limit=16):
        self.board = board
        self.model = model.to(DEVICE) if model is not None else None
        self.search_depth = search_depth
        self.candidate_limit = candidate_limit
        self.black_winner_reward = 1.0
        self.white_winner_reward = 0.0
        self.draw_reward = 0.5

    def select_best_action(self, actions):
        """选择当前玩家的最优动作，返回 (落子后状态, 动作)。"""
        if not actions:
            return None, None

        player = int(self.board.current_player)
        best_action = self._choose_action(actions, player)
        next_state = self.board.get_state().clone()
        next_state[player - 1, best_action[0], best_action[1]] = 1
        return next_state, best_action

    def _choose_action(self, actions, player):
        winning_move = self._find_immediate_win(actions, player)
        if winning_move is not None:
            return winning_move

        opponent = self._opponent(player)
        blocking_move = self._find_immediate_win(actions, opponent)
        if blocking_move is not None:
            return blocking_move

        ordered_actions = self._order_actions(actions, player)[:self.candidate_limit]
        best_score = -float('inf')
        best_action = ordered_actions[0]
        alpha = -float('inf')
        beta = float('inf')

        for x, y in ordered_actions:
            self.board.board[x, y] = player
            if self.board.check_winner(x, y):
                score = self.WIN_SCORE
            else:
                score = -self._negamax(self.search_depth - 1, opponent, -beta, -alpha)
            self.board.board[x, y] = SPACE_CHESS

            if score > best_score:
                best_score = score
                best_action = (x, y)
            alpha = max(alpha, best_score)
        return best_action

    def _negamax(self, depth, player, alpha, beta):
        if depth == 0 or self.board.is_full():
            return self._evaluate(player)

        actions = self._order_actions(self.board.get_valid_actions(), player)[:self.candidate_limit]
        if not actions:
            return 0

        opponent = self._opponent(player)
        best_score = -float('inf')
        for x, y in actions:
            self.board.board[x, y] = player
            if self.board.check_winner(x, y):
                score = self.WIN_SCORE + depth
            else:
                score = -self._negamax(depth - 1, opponent, -beta, -alpha)
            self.board.board[x, y] = SPACE_CHESS

            best_score = max(best_score, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return best_score

    def _order_actions(self, actions, player):
        center = self.board.size // 2
        return sorted(
            actions,
            key=lambda action: (
                self._move_score(action, player),
                -abs(action[0] - center) - abs(action[1] - center),
            ),
            reverse=True,
        )

    def _move_score(self, action, player):
        x, y = action
        opponent = self._opponent(player)
        self.board.board[x, y] = player
        attack = self._local_score(x, y, player)
        self.board.board[x, y] = SPACE_CHESS

        self.board.board[x, y] = opponent
        defense = self._local_score(x, y, opponent)
        self.board.board[x, y] = SPACE_CHESS
        return attack * 1.15 + defense

    def _local_score(self, x, y, player):
        score = 0
        for dx, dy in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            count = 1
            open_ends = 0
            nx, ny = x + dx, y + dy
            while 0 <= nx < self.board.size and 0 <= ny < self.board.size and self.board.board[nx, ny] == player:
                count += 1
                nx += dx
                ny += dy
            if 0 <= nx < self.board.size and 0 <= ny < self.board.size and self.board.board[nx, ny] == SPACE_CHESS:
                open_ends += 1

            nx, ny = x - dx, y - dy
            while 0 <= nx < self.board.size and 0 <= ny < self.board.size and self.board.board[nx, ny] == player:
                count += 1
                nx -= dx
                ny -= dy
            if 0 <= nx < self.board.size and 0 <= ny < self.board.size and self.board.board[nx, ny] == SPACE_CHESS:
                open_ends += 1

            if count >= self.board.win_num:
                score += self.WIN_SCORE
            elif open_ends > 0:
                score += self.PATTERN_SCORE.get(count, 0) * open_ends
        return score

    def _evaluate(self, player):
        opponent = self._opponent(player)
        score = self._evaluate_windows(player) - self._evaluate_windows(opponent) * 1.05
        if self.model is not None:
            score += self._model_score(player) * 50
        return score

    def _evaluate_windows(self, player):
        total = 0
        size = self.board.size
        win_num = self.board.win_num
        opponent = self._opponent(player)
        board = self.board.board
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for x in range(size):
            for y in range(size):
                for dx, dy in directions:
                    end_x = x + (win_num - 1) * dx
                    end_y = y + (win_num - 1) * dy
                    if not (0 <= end_x < size and 0 <= end_y < size):
                        continue
                    own = 0
                    opp = 0
                    for i in range(win_num):
                        value = board[x + i * dx, y + i * dy]
                        if value == player:
                            own += 1
                        elif value == opponent:
                            opp += 1
                    if opp == 0:
                        total += self.PATTERN_SCORE.get(own, 0)
        return total

    def _model_score(self, player):
        self.model.eval()
        with torch.no_grad():
            black_win_rate = float(self.model(self.board.get_state().unsqueeze(0)).squeeze().item())
        return black_win_rate if player == BLACK_CHESS else 1.0 - black_win_rate

    def _find_immediate_win(self, actions, player):
        for x, y in self._order_actions(actions, player):
            self.board.board[x, y] = player
            is_win = self.board.check_winner(x, y)
            self.board.board[x, y] = SPACE_CHESS
            if is_win:
                return (x, y)
        return None

    @staticmethod
    def _opponent(player):
        return BLACK_CHESS + WHITE_CHESS - player

    def explore(self, game_idx, valid_actions):
        """动作探索。"""
        epsilon = self.get_dynamic_epsilon(game_idx)
        if random.random() < epsilon:
            current_state = self.board.get_state().clone()
            player_channel = self.board.current_player - 1
            random_action = random.choice(valid_actions)
            x, y = random_action
            current_state[player_channel, x, y] = 1
            return current_state, random_action
        return self.select_best_action(valid_actions)

    def self_play(self, num_steps, num_games=10):
        """AI 自我对弈生成训练数据。"""
        training_data = []

        for game_idx in range(num_steps * num_games + 1, num_steps * num_games + num_games + 1):
            self.board.reset()
            game_history = []

            start_time = time.time()
            while True:
                valid_actions = self.board.get_valid_actions()
                if not valid_actions:
                    print('平局', end=' ')
                    self.collect_training_data(training_data, game_history, self.draw_reward)
                    break

                state, action = self.explore(game_idx, valid_actions)
                x, y = action
                game_history.append((state, action))

                success, winner = self.board.make_move(x, y)
                if not success:
                    print('落子失败')
                    continue

                if winner is None:
                    continue

                if winner == BLACK_CHESS:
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
        """根据游戏进度动态调整探索度。"""
        return min(max_epsilon, max(min_epsilon, 1 / (game_idx / scale)))

    def collect_training_data(self, training_data, game_history, reward):
        """收集训练数据，并做 8 种棋盘对称增强。"""
        reward_tensor = torch.tensor(reward, dtype=torch.float32)
        for history_state, _ in game_history:
            variants = [
                history_state,
                history_state.flip(dims=[2]),
                history_state.flip(dims=[1]),
                history_state.transpose(1, 2),
                history_state.flip(dims=[1, 2]).transpose(1, 2),
                history_state.rot90(k=1, dims=[1, 2]),
                history_state.rot90(k=2, dims=[1, 2]),
                history_state.rot90(k=3, dims=[1, 2]),
            ]
            for state in variants:
                training_data.append((state.clone(), reward_tensor))
        return training_data


def train_model(model, training_data, epochs=5):
    """训练模型。"""
    if not training_data:
        print('没有训练数据，跳过训练。')
        return

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    states = torch.stack([data[0] for data in training_data])
    rewards = torch.stack([data[1] for data in training_data])

    dataset = torch.utils.data.TensorDataset(states, rewards)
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

        print(f"Epoch {epoch + 1}/{epochs}, loss: {total_loss / len(dataloader):.4f}, cost: {time.time() - start:.2f}s")


if __name__ == "__main__":
    board = GomokuBoard(15, 5, DEVICE)
    model = BoardNet().to(DEVICE)
    ai = GomokuAI(board, model=model)
    steps = 10000
    for i in range(steps):
        print("开始自我对弈...")
        training_data = ai.self_play(i, num_games=10)
        print(f"生成了 {len(training_data)} 个训练样本")
        print("开始训练模型...")
        ai.model.train_model(training_data, epochs=5)
        torch.save(ai.model.state_dict(), 'gomoku_ai.pth')
