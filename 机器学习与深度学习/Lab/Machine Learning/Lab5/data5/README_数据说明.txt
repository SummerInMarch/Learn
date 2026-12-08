本目录为 Lab5（SVM）小体积数据文件，可直接运行二维部分实验：
    python svm_lab5.py --data-dir data5 --output-dir results

   training_1.txt / test_1.txt   数据集 1，三列纯文本：x1  x2  label
   training_2.txt / test_2.txt   数据集 2，格式同上
   training_3.text               非线性数据，格式同上（供 RBF 核使用）
   strimage.m                    MATLAB 读取 libsvm 稀疏图像并显示的示例

注意：手写数字部分所需的 train-01-images.svm（13 MB）与 test-01-images.svm（2.2 MB）
为课程下发的原始数据，体积较大未打入压缩包，请放回本目录后再运行数字识别与 SMO 部分。
