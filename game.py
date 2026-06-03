from pathlib import Path

import torch
import tkinter as tk
from tkinter import messagebox

from network import BoardNet, GomokuAI, GomokuBoard, DEVICE, BLACK_CHESS, WHITE_CHESS


class GobangGame:
    def __init__(self, root):
        self.SIZE = 15
        self.CELL_SIZE = 40
        self.MARGIN = self.CELL_SIZE // 2
        self.WIN_CONDITION = 5
        self.HUMAN_PLAYER = WHITE_CHESS
        self.AI_PLAYER = BLACK_CHESS

        self.root = root
        self.root.title("AlphaFive 五子棋")
        self.root.resizable(False, False)

        self.status = tk.StringVar(value="AI 执黑先手，请在棋盘交叉点落白棋。")
        tk.Label(root, textvariable=self.status, anchor="w").pack(fill="x", padx=10, pady=(8, 0))

        board_pixels = self.CELL_SIZE * self.SIZE
        self.canvas = tk.Canvas(root, width=board_pixels, height=board_pixels, bg="#E8C090")
        self.canvas.pack(padx=10, pady=10)

        controls = tk.Frame(root)
        controls.pack(fill="x", padx=10, pady=(0, 10))
        tk.Button(controls, text="重新开始", command=self.new_game).pack(side="left")

        self.board = GomokuBoard(self.SIZE, self.WIN_CONDITION, DEVICE)
        self.ai = GomokuAI(self.board, model=self.load_model(), search_depth=2, candidate_limit=14)
        self.game_over = False

        self.draw_board()
        self.canvas.bind("<Button-1>", self.on_click)
        self.root.after(200, self.ai_move)

    def load_model(self):
        """如果本地存在训练模型就加载；否则使用内置规则搜索 AI。"""
        model_paths = [Path("gomoku_ai.pth"), Path("model/gomoku_ai.pth")]
        for model_path in model_paths:
            if not model_path.exists():
                continue
            try:
                model = BoardNet()
                state_dict = torch.load(model_path, map_location=DEVICE)
                model.load_state_dict(state_dict)
                self.status.set(f"已加载模型：{model_path}")
                return model
            except Exception as exc:
                print(f"模型加载失败 {model_path}: {exc}")
        return None

    def new_game(self):
        self.board.reset()
        self.game_over = False
        self.canvas.delete("all")
        self.draw_board()
        self.canvas.bind("<Button-1>", self.on_click)
        self.status.set("AI 执黑先手，请在棋盘交叉点落白棋。")
        self.root.after(200, self.ai_move)

    def draw_board(self):
        """绘制棋盘网格线和星位。"""
        start = self.MARGIN
        end = self.CELL_SIZE * (self.SIZE - 1) + self.MARGIN
        for i in range(self.SIZE):
            offset = self.MARGIN + i * self.CELL_SIZE
            self.canvas.create_line(start, offset, end, offset)
            self.canvas.create_line(offset, start, offset, end)

        for row, col in [(3, 3), (3, 11), (7, 7), (11, 3), (11, 11)]:
            x = self.MARGIN + col * self.CELL_SIZE
            y = self.MARGIN + row * self.CELL_SIZE
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#553311", outline="")

    def draw_piece(self, row, col, player):
        color = "black" if player == BLACK_CHESS else "white"
        outline = "#111111" if player == BLACK_CHESS else "#888888"
        x = self.MARGIN + col * self.CELL_SIZE
        y = self.MARGIN + row * self.CELL_SIZE
        radius = self.CELL_SIZE // 2 - 3
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=color, outline=outline)

    def make_move(self, row, col):
        player = int(self.board.current_player)
        valid, winner = self.board.make_move(row, col)
        if valid:
            self.draw_piece(row, col, player)
        return valid, winner

    def on_click(self, event):
        if self.game_over or self.board.current_player != self.HUMAN_PLAYER:
            return

        col = round((event.x - self.MARGIN) / self.CELL_SIZE)
        row = round((event.y - self.MARGIN) / self.CELL_SIZE)

        if not (0 <= row < self.SIZE and 0 <= col < self.SIZE):
            return
        if not self.board.is_valid_move(row, col):
            self.status.set("这个位置已有棋子，请换一个交叉点。")
            return

        valid, winner = self.make_move(row, col)
        if not valid:
            return
        if self.check_show_game_over(winner):
            return

        self.status.set("AI 思考中...")
        self.root.after(80, self.ai_move)

    def check_show_game_over(self, winner):
        if winner is not None:
            winner_name = "黑棋" if winner == BLACK_CHESS else "白棋"
            self.status.set(f"游戏结束：{winner_name}获胜！")
            messagebox.showinfo("游戏结束", f"{winner_name}获胜！")
            self.game_over = True
            self.canvas.unbind("<Button-1>")
            return True

        if self.board.is_full():
            self.status.set("游戏结束：平局！")
            messagebox.showinfo("游戏结束", "平局！")
            self.game_over = True
            self.canvas.unbind("<Button-1>")
            return True
        return False

    def ai_move(self):
        if self.game_over or self.board.current_player != self.AI_PLAYER:
            return

        valid_actions = self.board.get_valid_actions()
        _, best_action = self.ai.select_best_action(valid_actions)
        if best_action is None:
            self.check_show_game_over(None)
            return

        row, col = best_action
        _, winner = self.make_move(row, col)
        if not self.check_show_game_over(winner):
            self.status.set("轮到你了。")


if __name__ == "__main__":
    root = tk.Tk()
    game = GobangGame(root)
    root.mainloop()
