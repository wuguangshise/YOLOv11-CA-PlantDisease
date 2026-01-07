#include <fstream>
#include <sstream>
#include <iostream>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

using namespace cv;
using namespace cv::dnn;
using namespace std;

class YOLO11Detector
{
public:
    YOLO11Detector(string modelPath, string labelPath, float confThreshold = 0.25f, float nmsThreshold = 0.45f);
    void detect(Mat& frame);

private:
    // YOLOv11 默认配置
    const int inpWidth = 640;
    const int inpHeight = 640;

    float confThreshold;
    float nmsThreshold;
    Net net;
    vector<string> class_names;
    vector<Scalar> colors;

    void drawPred(int classId, float conf, int left, int top, int right, int bottom, Mat& frame);
    vector<string> load_class_names(string path);
};

// 构造函数：初始化模型、标签和颜色
YOLO11Detector::YOLO11Detector(string modelPath, string labelPath, float confThreshold, float nmsThreshold)
{
    this->confThreshold = confThreshold;
    this->nmsThreshold = nmsThreshold;

    // 加载网络
    this->net = readNetFromONNX(modelPath);
    this->net.setPreferableBackend(DNN_BACKEND_OPENCV);
    this->net.setPreferableTarget(DNN_TARGET_CPU);

    // 加载标签
    this->class_names = load_class_names(labelPath);

    // 为每个类别生成随机颜色
    RNG rng(12345);
    for (int i = 0; i < class_names.size(); i++) {
        colors.push_back(Scalar(rng.uniform(0, 255), rng.uniform(0, 255), rng.uniform(0, 255)));
    }
}

// 辅助函数：加载标签文件
vector<string> YOLO11Detector::load_class_names(string path) {
    vector<string> names;
    ifstream ifs(path);
    string line;
    while (getline(ifs, line)) {
        if (!line.empty()) names.push_back(line);
    }
    return names;
}

// 绘图函数：参考 FastestDet 的样式并优化
void YOLO11Detector::drawPred(int classId, float conf, int left, int top, int right, int bottom, Mat& frame)
{
    Scalar color = colors[classId % colors.size()];

    // 1. 画检测框
    rectangle(frame, Point(left, top), Point(right, bottom), color, 2);

    // 2. 准备标签文本
    string label = format("%.2f", conf);
    if (classId >= 0 && classId < (int)class_names.size()) {
        label = class_names[classId] + ":" + label;
    }

    // 3. 计算文本背景区域，防止标签超出画面顶部
    int baseLine;
    Size labelSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
    top = max(top, labelSize.height);

    // 画实心背景矩形
    rectangle(frame, Point(left, top - labelSize.height - 5),
        Point(left + labelSize.width, top + baseLine), color, FILLED);

    // 画白色文字
    putText(frame, label, Point(left, top - 2), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255), 1);
}

// 核心检测逻辑
void YOLO11Detector::detect(Mat& frame)
{
    if (frame.empty()) return;

    // 1. 预处理：YOLOv11 训练时使用 RGB 格式
    Mat blob = blobFromImage(frame, 1 / 255.0, Size(this->inpWidth, this->inpHeight), Scalar(0, 0, 0), true, false);
    this->net.setInput(blob);

    // 2. 推理
    vector<Mat> outs;
    this->net.forward(outs, this->net.getUnconnectedOutLayersNames());

    if (outs.empty()) return;

    // 3. 解析输出 (YOLOv11: [1, 4+nc, 8400])
    Mat output = outs[0];
    if (output.dims == 3) {
        output = output.reshape(1, output.size[1]); // -> [42, 8400]
    }
    output = output.t(); // -> [8400, 42]

    vector<float> confidences;
    vector<Rect> boxes;
    vector<int> classIds;

    float x_factor = (float)frame.cols / inpWidth;
    float y_factor = (float)frame.rows / inpHeight;

    float* pdata = (float*)output.data;
    int rows = output.rows;
    int cols = output.cols;

    for (int i = 0; i < rows; ++i) {
        // 获取类别分数段
        Mat scores = output.row(i).colRange(4, cols);
        Point classIdPoint;
        double max_class_score;
        minMaxLoc(scores, 0, &max_class_score, 0, &classIdPoint);

        if (max_class_score > this->confThreshold) {
            float cx = pdata[0];
            float cy = pdata[1];
            float w = pdata[2];
            float h = pdata[3];

            // 转换坐标并进行越界裁剪 (Clamp) - 参考 FastestDet 的细节
            int left = int((cx - 0.5 * w) * x_factor);
            int top = int((cy - 0.5 * h) * y_factor);
            int width = int(w * x_factor);
            int height = int(h * y_factor);

            // 裁剪逻辑：确保框在图像范围内
            left = max(0, left);
            top = max(0, top);
            width = min(width, frame.cols - left);
            height = min(height, frame.rows - top);

            if (width > 0 && height > 0) {
                confidences.push_back((float)max_class_score);
                boxes.push_back(Rect(left, top, width, height));
                classIds.push_back(classIdPoint.x);
            }
        }
        pdata += cols; // 移动到下一行
    }

    // 4. 非极大值抑制 (NMS)
    vector<int> indices;
    NMSBoxes(boxes, confidences, this->confThreshold, this->nmsThreshold, indices);

    // 5. 绘制最终结果
    for (int idx : indices) {
        Rect box = boxes[idx];
        this->drawPred(classIds[idx], confidences[idx], box.x, box.y,
            box.x + box.width, box.y + box.height, frame);
    }
}

int main()
{
    // 配置路径
    string model = "C:/Users/Administrator/Desktop/tomato_yolov11+CA/YOLOv11/ultralytics-main/tomato_YOLOv11/train_yolo11n_scratch/weights/best.onnx";
    string labels = "C:/Users/Administrator/Desktop/c++/learn_cpp/label.txt";
    string imgPath = "D:/dataset/tomato-dataset/test/Early_blight/tomatoblight_jpg.rf.bbacef0cc6e27492e638ada72186cbe5.jpg";

    // 1. 初始化检测器
    YOLO11Detector detector(model, labels, 0.3f, 0.45f);

    // 2. 读取单张图片测试
    Mat frame = imread(imgPath);
    if (frame.empty()) {
        cerr << "无法读取测试图片!" << endl;
        return -1;
    }

    // 3. 执行检测
    detector.detect(frame);

    // 4. 显示结果
    namedWindow("YOLOv11 Object Detection", WINDOW_NORMAL);
    imshow("YOLOv11 Object Detection", frame);

    cout << "检测完成，按任意键退出。" << endl;
    waitKey(0);

    return 0;
}