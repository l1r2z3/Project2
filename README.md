# Project 2: Classifier Visualization

本项目使用 Matplotlib 可视化已拟合分类器在 Iris 数据集上的预测边界与概率分布。基于 scikit-learn 提供的模型，无需重新训练，直接对探测网格进行前向推理与图形渲染。

## 环境依赖
- Python 3.9 或更高版本
- NumPy
- Matplotlib
- scikit-learn

如未安装依赖，请先运行：
```
python -m pip install -r requirements.txt
```
## 文件说明
tasks.py：核心代码。包含了完成全部 4 个任务 (2D 决策区域、2D 概率面板、3D 决策平面、3D 概率空间) 以及扩展任务（边界与概率叠加）的 Matplotlib 实现。

outputs/：输出的图表文件夹。包含所有的核心图与扩展图（如 `logistic_regions.png`, `boundary_3d.png`, `3d_boundary_probability.png` 等）。

## 如何复现结果 
(此处不提供main.py)

1.任务1-3输出
请运行：
```
python main.py --completed
```
2.扩展任务输出
请将mian.py文件中的

    jobs.extend([("boundary_3d",lambda ax:plot_boundary_3d(ax,model3,X3,y3),"3d"),
                 ("probability_3d",lambda ax:plot_probability_3d(ax,model3,X3,y3),"3d")])
替换为

    jobs.extend([("boundary_3d",lambda ax:plot_boundary_3d(ax,model3,X3,y3),"3d"),

                 ("probability_3d",lambda ax:plot_probability_3d(ax,model3,X3,y3),"3d"),
            
                 ("3d_boundary_probability",lambda ax:plot_3d_boundary_probability(ax,model3,X3,y3),"3d")])

然后运行：
```
python main.py --completed
```

## 贡献说明
本项目代码由本人参照课程PPT独立完成，AI辅助查找函数及报告填写。
