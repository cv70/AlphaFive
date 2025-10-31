import torch
from network import BoardNet, GomokuAI, GomokuBoard, DEVICE, BLACK_CHESS
import tkinter as tk
from tkinter import messagebox

class GobangGame:
    def __init__(self, root):
        # 游戏常量
        self.SIZE = 15  # 棋盘大小（15x15）
        self.CELL_SIZE = 40  # 每个格子的像素大小
        self.WIN_CONDITION = 5  # 连成5子获胜

        # 初始化变量
        self.root = root
        self.root.title("五子棋")
        self.canvas = tk.Canvas(
            root,
            width=self.CELL_SIZE * self.SIZE,
            height=self.CELL_SIZE * self.SIZE,
            bg="#E8C090"  # 棋盘底色（木色）
        )
        self.canvas.pack()

        self.board = GomokuBoard(self.SIZE, self.WIN_CONDITION, DEVICE)
        model = BoardNet()
        model.load_state_dict(torch.load(r'C:\Users\25486\workspace\AlphaFive\gomoku_ai.pth'))
        self.ai = GomokuAI(self.board, model)
        self.steps = 0

        # 绘制棋盘网格
        self.draw_board()

        # 绑定鼠标点击事件（落子）
        self.canvas.bind("<Button-1>", self.on_click)

        self.ai_move()

    def draw_board(self):
        """绘制棋盘网格线"""
        for i in range(self.SIZE):
            # 横线
            self.canvas.create_line(
                self.CELL_SIZE // 2,
                self.CELL_SIZE // 2 + i * self.CELL_SIZE,
                self.CELL_SIZE * (self.SIZE - 1) + self.CELL_SIZE // 2,
                self.CELL_SIZE // 2 + i * self.CELL_SIZE
            )
            # 竖线
            self.canvas.create_line(
                self.CELL_SIZE // 2 + i * self.CELL_SIZE,
                self.CELL_SIZE // 2,
                self.CELL_SIZE // 2 + i * self.CELL_SIZE,
                self.CELL_SIZE * (self.SIZE - 1) + self.CELL_SIZE // 2
            )

    def make_move(self, row, col):
        """落子"""
        # 绘制棋子（黑/白）
        color = 'black' if self.board.current_player == BLACK_CHESS else 'white'
        x = self.CELL_SIZE // 2 + col * self.CELL_SIZE
        y = self.CELL_SIZE // 2 + row * self.CELL_SIZE
        radius = self.CELL_SIZE // 2 - 2  # 棋子半径（略小于格子）
        self.canvas.create_oval(
            x - radius, y - radius,
            x + radius, y + radius,
            fill=color
        )
        return self.board.make_move(row, col)

    def on_click(self, event):
        """处理鼠标点击事件（落子逻辑）"""
        # 如果是AI回合，忽略人类点击
        if self.board.current_player == 1 and self.ai is not None:
            return

        # 计算点击位置对应的棋盘坐标（行/列）
        col = event.x // self.CELL_SIZE
        row = event.y // self.CELL_SIZE

        # 检查落子是否合法（在棋盘范围内且位置为空）
        if 0 <= row < self.SIZE and 0 <= col < self.SIZE and self.board.board[row][col] == 0:
            # 人类玩家下棋
            self.steps += 1
            vaild, winner = self.make_move(row, col)
            if not vaild:
                return
            done = self.check_show_game_over(winner)
            if done:
                return

            # 如果启用了AI模式则AI下棋
            self.ai_move()
            print(self.ai.board.board)
            # self.root.after(100, self.ai_move)

    def check_show_game_over(self, winner):
        # 检查是否获胜
        if winner is not None:
            winner = "黑棋" if winner else "白棋"
            messagebox.showinfo("游戏结束", f"{winner}获胜！")
            self.canvas.unbind("<Button-1>")  # 游戏结束后禁用点击
            return True

        # 检查是否平局（棋盘下满）
        if all(self.board.board[i][j] != 0 for i in range(self.SIZE) for j in range(self.SIZE)):
            messagebox.showinfo("游戏结束", "平局！")
            self.canvas.unbind("<Button-1>")
            return True

        return False

    def ai_move(self):
        """AI执行落子"""
        if self.ai is None:
            return
        # 使用AI选择动作
        self.steps += 1
        valid_actions = self.ai.board.get_valid_actions(self.steps)
        _, best_action = self.ai.select_best_action(valid_actions)
        row, col = best_action
        
        # 执行AI落子
        _, winner = self.make_move(row, col)
        self.check_show_game_over(winner)

if __name__ == "__main__":
    root = tk.Tk()
    game = GobangGame(root)
    root.mainloop()
