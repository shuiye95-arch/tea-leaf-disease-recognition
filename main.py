def main():
    print("=" * 60)
    print("          茶叶病虫害检测系统")
    print("=" * 60)
    print("1. 📊 数据划分（去重 + 按叶片分组，无泄漏）")
    print("2. 🚀 训练模型（完整改进模型 -> best_model.pth）")
    print("3. 📈 评估模型性能（测试集）")
    print("4. 🎯 生成混淆矩阵")
    print("5. 👁️ Grad-CAM可视化")
    print("6. 🧪 消融实验（4 个模型变体）")
    print("7. 📦 模型轻量化对比")
    print("8. 🔍 检查数据划分是否泄漏")
    print("9. ❌ 退出")

    while True:
        choice = input("\n请选择操作 (1-9): ").strip()

        if choice == '1':
            print("开始数据划分...")
            from data_aug import TeaDataAugmentation
            TeaDataAugmentation().process_dataset("data/raw", "data/processed")

        elif choice == '2':
            print("开始训练模型...")
            from train import main as train_main
            train_main([])

        elif choice == '3':
            print("开始评估模型...")
            from eval import main as eval_main
            eval_main([])

        elif choice == '4':
            print("生成混淆矩阵...")
            from confusion_matrix import main as cm_main
            cm_main()

        elif choice == '5':
            print("Grad-CAM可视化...")
            from grad_cam_vis import main as cam_main
            cam_main()

        elif choice == '6':
            print("消融实验（耗时较长，可随时中断，重新运行会跳过已完成的变体）...")
            from xiaorongDUIBI import main as ablation_main
            ablation_main([])

        elif choice == '7':
            from model_quantization import main as q_main
            q_main([])

        elif choice == '8':
            from data_aug import verify_split
            verify_split("data/processed")

        elif choice == '9':
            print("👋 再见!")
            break

        else:
            print("❌ 无效选择，请重新输入!")


if __name__ == "__main__":
    main()
