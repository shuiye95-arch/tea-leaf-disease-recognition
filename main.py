def main():
    print("=" * 60)
    print("          茶叶病虫害检测系统")
    print("=" * 60)
    print("1. 📊 数据预处理和数据增强")
    print("2. 🚀 训练模型")
    print("3. 📈 评估模型性能")
    print("4. 🎯 生成混淆矩阵")
    print("5. 👁️ Grad-CAM可视化")
    print("6. ❌ 退出")

    while True:
        choice = input("\n请选择操作 (1-6): ").strip()

        if choice == '1':
            print("开始数据预处理和数据增强...")
            from data_aug import TeaDataAugmentation
            aug = TeaDataAugmentation()
            aug.process_dataset("data/raw", "data/processed")
            print("✅ 数据预处理完成!")

        elif choice == '2':
            print("开始训练模型...")
            from train import main as train_main
            train_main()

        elif choice == '3':
            print("开始评估模型...")
            from eval import main as eval_main
            eval_main()

        elif choice == '4':
            print("生成混淆矩阵...")
            from confusion_matrix import plot_confusion_matrix
            from train_config import TrainConfig
            config = TrainConfig()
            plot_confusion_matrix('best_model.pth', config)

        elif choice == '5':
            print("Grad-CAM可视化...")
            from grad_cam_vis import visualize_multiple_samples
            from train_config import TrainConfig
            config = TrainConfig()
            visualize_multiple_samples('best_model.pth', config)

        elif choice == '6':
            print("👋 再见!")
            break

        else:
            print("❌ 无效选择，请重新输入!")


if __name__ == "__main__":
    main()