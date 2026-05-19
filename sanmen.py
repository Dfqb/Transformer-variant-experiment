import tkinter as tk
from tkinter import ttk
import random


class MontyHallProblem:
    def __init__(self, root):
        self.root = root
        self.root.title("三门问题模拟")
        self.root.geometry("800x600")

        # 初始化游戏变量
        self.doors = [1, 2, 3]  # 三扇门
        self.prize_door = None  # 奖品所在的门
        self.player_choice = None  # 玩家初始选择
        self.host_open = None  # 主持人打开的门
        self.switch_choice = None  # 换门后的选择

        # 统计数据
        self.stats = {
            "不换门获胜": 0,
            "不换门失败": 0,
            "换门获胜": 0,
            "换门失败": 0,
            "总游戏次数": 0
        }

        # 创建界面布局
        self.create_widgets()

    def create_widgets(self):
        # 游戏标题
        title_label = tk.Label(self.root, text="三门问题模拟", font=("Arial", 20, "bold"))
        title_label.pack(pady=20)

        # 门的选择区域
        door_frame = tk.Frame(self.root)
        door_frame.pack(pady=10)

        self.door_buttons = []
        for door_num in self.doors:
            btn = tk.Button(
                door_frame,
                text=f"门 {door_num}",
                font=("Arial", 14),
                width=10,
                height=3,
                command=lambda num=door_num: self.choose_door(num)
            )
            btn.pack(side=tk.LEFT, padx=10)
            self.door_buttons.append(btn)

        # 主持人开门后的操作区域
        self.action_frame = tk.Frame(self.root)
        self.switch_btn = tk.Button(
            self.action_frame,
            text="换门",
            font=("Arial", 12),
            width=10,
            command=self.switch_door
        )
        self.no_switch_btn = tk.Button(
            self.action_frame,
            text="不换门",
            font=("Arial", 12),
            width=10,
            command=self.no_switch_door
        )

        # 结果显示区域
        self.result_label = tk.Label(self.root, text="", font=("Arial", 14))
        self.result_label.pack(pady=20)

        # 统计表格区域
        stats_label = tk.Label(self.root, text="统计结果", font=("Arial", 16, "bold"))
        stats_label.pack(pady=10)

        # 创建表格
        self.tree = ttk.Treeview(self.root, columns=("结果", "次数", "胜率"), show="headings")
        self.tree.heading("结果", text="策略")
        self.tree.heading("次数", text="次数")
        self.tree.heading("胜率", text="胜率(%)")

        # 设置列宽
        self.tree.column("结果", width=100)
        self.tree.column("次数", width=100)
        self.tree.column("胜率", width=100)

        self.tree.pack(pady=10)

        # 重置按钮
        reset_btn = tk.Button(
            self.root,
            text="重新开始",
            font=("Arial", 12),
            width=15,
            command=self.reset_game
        )
        reset_btn.pack(pady=20)

        # 初始化统计表格
        self.update_stats_table()

    def choose_door(self, door_num):
        """玩家选择初始门"""
        # 随机选择奖品所在的门
        self.prize_door = random.choice(self.doors)
        self.player_choice = door_num

        # 禁用所有门按钮
        for btn in self.door_buttons:
            btn.config(state=tk.DISABLED)

        # 主持人打开一扇没有奖品且不是玩家选择的门
        self.host_open = self.get_host_door()

        # 显示主持人开门信息
        self.result_label.config(text=f"主持人打开了门 {self.host_open}，里面没有奖品！")

        # 显示换门/不换门按钮
        self.switch_btn.pack(side=tk.LEFT, padx=10)
        self.no_switch_btn.pack(side=tk.LEFT, padx=10)
        self.action_frame.pack(pady=10)

    def get_host_door(self):
        """确定主持人要打开的门"""
        # 排除玩家选择的门和奖品所在的门
        available_doors = [d for d in self.doors if d != self.player_choice and d != self.prize_door]

        # 如果只有一个可选门，直接返回
        if len(available_doors) == 1:
            return available_doors[0]
        # 否则随机选一个
        return random.choice(available_doors)

    def switch_door(self):
        """玩家选择换门"""
        # 计算换门后的选择，增加空列表防御性判断
        available_doors = [d for d in self.doors if d != self.player_choice and d != self.host_open]
        if not available_doors:
            self.result_label.config(text="出现异常，无法换门！")
            return
        self.switch_choice = available_doors[0]

        # 判断是否获胜
        is_win = self.switch_choice == self.prize_door

        # 更新统计数据
        self.stats["总游戏次数"] += 1
        if is_win:
            self.stats["换门获胜"] += 1
            self.result_label.config(text=f"你选择换门到 {self.switch_choice}，恭喜你赢了！奖品在门 {self.prize_door}")
        else:
            self.stats["换门失败"] += 1
            self.result_label.config(text=f"你选择换门到 {self.switch_choice}，很遗憾你输了！奖品在门 {self.prize_door}")

        # 禁用操作按钮并更新统计
        self.disable_action_buttons()
        self.update_stats_table()

    def no_switch_door(self):
        """玩家选择不换门"""
        # 判断是否获胜
        is_win = self.player_choice == self.prize_door

        # 更新统计数据
        self.stats["总游戏次数"] += 1
        if is_win:
            self.stats["不换门获胜"] += 1
            self.result_label.config(text=f"你选择不换门，恭喜你赢了！奖品在门 {self.prize_door}")
        else:
            self.stats["不换门失败"] += 1
            self.result_label.config(text=f"你选择不换门，很遗憾你输了！奖品在门 {self.prize_door}")

        # 禁用操作按钮并更新统计
        self.disable_action_buttons()
        self.update_stats_table()

    def disable_action_buttons(self):
        """禁用换门/不换门按钮"""
        self.switch_btn.config(state=tk.DISABLED)
        self.no_switch_btn.config(state=tk.DISABLED)

    def reset_game(self):
        """重置游戏状态"""
        # 启用所有门按钮
        for btn in self.door_buttons:
            btn.config(state=tk.NORMAL)

        # 隐藏操作按钮
        self.action_frame.pack_forget()

        # 清空结果显示
        self.result_label.config(text="")

        # 重置游戏变量
        self.prize_door = None
        self.player_choice = None
        self.host_open = None
        self.switch_choice = None

    def update_stats_table(self):
        """更新统计表格"""
        # 清空现有表格内容
        for item in self.tree.get_children():
            self.tree.delete(item)

        # 计算各类别的总次数和胜率
        total_switch = self.stats["换门获胜"] + self.stats["换门失败"]
        total_no_switch = self.stats["不换门获胜"] + self.stats["不换门失败"]

        # 正确计算每个结果的胜率（占对应策略总次数的比例）
        switch_win_rate = (self.stats["换门获胜"] / total_switch * 100) if total_switch > 0 else 0
        switch_lose_rate = (self.stats["换门失败"] / total_switch * 100) if total_switch > 0 else 0
        no_switch_win_rate = (self.stats["不换门获胜"] / total_no_switch * 100) if total_no_switch > 0 else 0
        no_switch_lose_rate = (self.stats["不换门失败"] / total_no_switch * 100) if total_no_switch > 0 else 0

        # 插入正确的统计数据
        self.tree.insert("", tk.END, values=("换门获胜", self.stats["换门获胜"], f"{switch_win_rate:.2f}"))
        self.tree.insert("", tk.END, values=("换门失败", self.stats["换门失败"], f"{switch_lose_rate:.2f}"))
        self.tree.insert("", tk.END, values=("不换门获胜", self.stats["不换门获胜"], f"{no_switch_win_rate:.2f}"))
        self.tree.insert("", tk.END, values=("不换门失败", self.stats["不换门失败"], f"{no_switch_lose_rate:.2f}"))
        self.tree.insert("", tk.END, values=("总计", self.stats["总游戏次数"], "-"))


if __name__ == "__main__":
    root = tk.Tk()
    app = MontyHallProblem(root)
    root.mainloop()