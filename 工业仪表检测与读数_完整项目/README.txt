================================================================
        工业仪表检测与读数 —— 项目包
================================================================

【目录说明】

  code/          - 所有 Python 源码脚本（Step1-5 + Web UI）
  config/        - 配置文件（dial_centers.json, dataset.yaml）
  model/weights/ - 训练好的 YOLOv11n 模型权重（best.pt）
  report/        - 实验报告（Markdown）+ 全部 28 张图表素材
  data/          - 预留空目录，解压数据集到此

【数据集】
  数据集需单独下载：
  meter_det: https://bj.bcebos.com/paddlex/examples/meter_reader/datasets/meter_det.tar.gz
  meter_seg: https://bj.bcebos.com/paddlex/examples/meter_reader/datasets/meter_seg.tar.gz
  
  解压后结构：
    data/meter_det/{train,test,annotations}
    data/meter_seg/{images/{train,val},annotations/{train,val}}

【启动 Web UI】
  cd code
  set KMP_DUPLICATE_LIB_OK=TRUE
  python wui77.py
  浏览器打开 http://localhost:7877

【环境要求】
  Python 3.10+
  pip install ultralytics opencv-python numpy pandas pillow matplotlib easyocr gradio scikit-image scipy

================================================================
