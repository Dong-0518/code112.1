"""
主程序：整合所有模块
"""
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from config import Config
from utils import (set_seed, visualize_features, plot_distance_matrix, save_features,
                   plot_distance_distribution, plot_feature_correlation, 
                   plot_species_feature_comparison, plot_clustering_dendrogram,
                   plot_feature_statistics, detect_outliers, numpy_to_nexus_file)
from data_loader import load_dataset, create_dataloaders
from models import create_model
from trainer import train_model
from feature_extractor import extract_all_features, FeatureExtractor
from phylogeny import build_phylogenetic_trees, calculate_distance_matrix

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='植物系统发育树构建')
    parser.add_argument('--mode', type=str, default='full', 
                        choices=['train', 'extract', 'phylogeny', 'full'],
                        help='运行模式: train(仅训练), extract(仅提取特征), phylogeny(仅构建树), full(完整流程)')
    parser.add_argument('--image_type', type=str, default='specimen',
                        choices=['specimen', 'habitat'],
                        help='图像类型: specimen(标本) 或 habitat(生境)')
    parser.add_argument('--model_type', type=str, default='resnet50',
                        choices=['resnet50', 'vit_b16', 'inception_resnet_v2'],
                        help='模型类型')
    parser.add_argument('--skip_training', action='store_true',
                        help='跳过训练，直接使用预训练模型')
    
    args = parser.parse_args()
    
    # 创建配置
    config = Config()
    config.MODEL_TYPE = args.model_type
    config.create_output_dirs()
    
    # 设置随机种子
    set_seed(config.SEED)
    
    # 确定数据路径
    if args.image_type == 'specimen':
        data_path = config.SPECIMEN_PATH
        # 优先使用my_dataset_blurred，如果不存在则使用results_plantsam
        if not os.path.exists(data_path):
            data_path = "数据集/标本图像/results_plantsam"
    else:
        data_path = config.HABITAT_PATH
    
    print("=" * 60)
    print("植物系统发育树构建系统")
    print("=" * 60)
    print(f"图像类型: {args.image_type}")
    print(f"数据路径: {data_path}")
    print(f"模型类型: {config.MODEL_TYPE}")
    print(f"特征维度: {config.FEATURE_DIM}")
    print(f"设备: {config.DEVICE}")
    print("=" * 60)
    
    # 加载数据集
    print("\n[1/5] 加载数据集...")
    image_paths, labels, species_names = load_dataset(data_path, args.image_type)
    
    if len(image_paths) == 0:
        print("错误: 没有找到图像数据！")
        return
    
    # 创建数据加载器
    print("\n[2/5] 创建数据加载器...")
    train_loader, val_loader, test_loader = create_dataloaders(
        image_paths, labels,
        batch_size=config.BATCH_SIZE,
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        test_ratio=config.TEST_RATIO,
        use_triplet=True,
        image_size=config.IMAGE_SIZE,
        num_workers=config.NUM_WORKERS,
        model_type=config.MODEL_TYPE
    )
    
    # 训练模型
    model_path = os.path.join(config.OUTPUT_DIR, "models", f"{config.MODEL_TYPE}_best.pth")
    
    if args.mode in ['train', 'full'] and not args.skip_training:
        print("\n[3/5] 训练模型...")
        model, train_losses, val_losses, train_accuracies, val_accuracies = train_model(config, train_loader, val_loader)
        
        # 绘制训练损失曲线
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss', linewidth=2)
        plt.plot(val_losses, label='Validation Loss', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        loss_curve_path = os.path.join(config.OUTPUT_DIR, "figures", "training_loss_curve.pdf")
        plt.savefig(loss_curve_path, bbox_inches='tight', format='pdf')
        plt.close()
        print(f"训练损失曲线已保存到: {loss_curve_path}")

        # 绘制训练准确率曲线
        plt.figure(figsize=(10, 6))
        plt.plot(train_accuracies, label='Training Accuracy', linewidth=2)
        plt.plot(val_accuracies, label='Validation Accuracy', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Training Accuracy Curve', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        acc_curve_path = os.path.join(config.OUTPUT_DIR, "figures", "training_accuracy_curve.pdf")
        plt.savefig(acc_curve_path, bbox_inches='tight', format='pdf')
        plt.close()
        print(f"训练准确率曲线已保存到: {acc_curve_path}")
    else:
        print("\n[3/5] 跳过训练")
    
    # 提取特征或加载特征
    if args.mode in ['extract', 'full']:
        print("\n[4/5] 提取特征...")
        
        # 使用训练好的模型或预训练模型 (已修复加载逻辑)
        if os.path.exists(model_path):
            print(f"发现本地权重文件，准备加载: {model_path}")
            features, labels, image_paths = extract_all_features(
                config, test_loader, model_path
            )
        else:
            print("未发现本地权重文件，使用默认预训练模型。")
            features, labels, image_paths = extract_all_features(
                config, test_loader, None
            )
            
    elif args.mode == 'phylogeny':
        print("\n[4/5] 模式为 phylogeny：正在从本地加载已提取的特征文件...")
        from utils import load_features
        feature_path = os.path.join(
            config.OUTPUT_DIR, 
            "features", 
            f"{args.image_type}_{config.MODEL_TYPE}_features.npz"
        )
        if not os.path.exists(feature_path):
            print(f"错误: 找不到特征文件 {feature_path}！请先运行 --mode extract")
            return
            
        features, labels, loaded_names = load_features(feature_path)
        
        if loaded_names is not None:
            species_names = loaded_names
            
        image_paths = [] 
        print(f"成功加载特征：共有 {len(features)} 个样本")

    if args.mode in ['extract', 'full', 'phylogeny']:
        # 计算物种级特征
        from utils import calculate_species_features
        species_features, species_names_clean = calculate_species_features(
            features, labels, all_species_names=species_names, aggregation='mean'
        )
        
        print(f"提取了 {len(species_features)} 个物种的特征")
        
        # ==================== 矩阵融合法（动态命名版） ====================
        import pandas as pd
        import gower  
        from scipy.spatial.distance import pdist, squareform

        print("\n[Trait Fusion] 正在执行性状筛选与等权融合策略...")
        trait_path = "features.csv" 

        if os.path.exists(trait_path):
            if trait_path.endswith('.xlsx') or trait_path.endswith('.xls'):
                trait_df = pd.read_excel(trait_path)
            else:
                try:
                    trait_df = pd.read_csv(trait_path, encoding='utf-8')
                except UnicodeDecodeError:
                    trait_df = pd.read_csv(trait_path, encoding='gbk')
            
            trait_df.columns = ['Species', 'Hair_structures', 'Leaf_Phenology', 'Min_pedicel_length', 'Max_pedicel_length']
            trait_df.set_index('Species', inplace=True)
            
            # ================== 🌟 在这里选择您想要的性状 ==================
            # 我们在这里建立一个“权重字典”，解决果梗长度“权重翻倍”的陷阱
            trait_weights_dict = {
                'Hair_structures': 1.0,      # 毛被：完整 1 票
                'Leaf_Phenology': 1.0,       # 落叶：完整 1 票
                'Min_pedicel_length': 0.5,   # 果梗最小：0.5 票
                'Max_pedicel_length': 0.5    # 果梗最大：0.5 票 (两者合计 1 票)
            }

            # 在这里注释/取消注释你想加入的性状
            selected_traits = [
                'Hair_structures', 
                'Leaf_Phenology', 
                'Min_pedicel_length', 
                'Max_pedicel_length'
            ]
            
            # 动态生成对应的权重数组 (提取被选中的性状的权重)
            current_weights = np.array([trait_weights_dict[t] for t in selected_traits])
            
            print(f"当前选用的性状: {selected_traits}")
            print(f"对应的性状权重: {current_weights}")
            
            # 🌟 新增：动态生成文件夹后缀 (加入了权重标识防止覆盖旧文件)
            if len(selected_traits) == 4:
                trait_suffix = "all" # 改名，防止覆盖之前的等权树
            elif len(selected_traits) > 0:
                trait_suffix = "-".join(selected_traits) + "_weighted"
            else:
                trait_suffix = "no_traits"
            # =============================================================

            trait_matrix = trait_df[selected_traits].copy()
            
            for col in trait_matrix.columns:
                if col in ['Hair_structures', 'Leaf_Phenology']:
                    trait_matrix[col] = trait_matrix[col].astype(object) 
                else:
                    trait_matrix[col] = trait_matrix[col].astype(np.float64) 

            dl_df = pd.DataFrame(species_features, index=species_names_clean)
            merged_df = dl_df.join(trait_matrix, how='inner')
            species_names_clean = merged_df.index.tolist()
            print(f"对齐后剩余 {len(species_names_clean)} 个物种。")

            dl_matrix = merged_df.drop(columns=selected_traits).values
            trait_final_matrix = merged_df[selected_traits]

            print("计算深度学习特征的欧氏距离矩阵...")
            dist_dl = squareform(pdist(dl_matrix, metric='euclidean'))
            dist_dl_norm = dist_dl / np.max(dist_dl) 

            # 🌟 核心修改点：在这里把刚才生成的 current_weights 传给 gower_matrix
            print("计算选中性状的【加权】 Gower 距离矩阵...")
            dist_trait = gower.gower_matrix(trait_final_matrix, weight=current_weights)

            WEIGHT_DL = 0.5    
            WEIGHT_TRAIT = 0.5 
            matrix_fused = (WEIGHT_DL * dist_dl_norm) + (WEIGHT_TRAIT * dist_trait)
            print(f"矩阵融合完成！深度学习大权重={WEIGHT_DL}, 性状大权重={WEIGHT_TRAIT}")
            # =========================================================================
            # 调用您的原生 phylogeny 逻辑，应用单系性限制，并输出 Nexus/Newick
            # =========================================================================
            
            # --- 实验A：纯深度学习特征树 (Baseline 1) ---
            print("\n[5.1/5] 正在应用您的限制逻辑，构建纯深度学习树...")
            build_phylogenetic_trees(
                dl_matrix,               
                species_names_clean,     
                methods=config.PHYLOGENY_METHODS,
                distance_metric='euclidean',
                output_dir=os.path.join(config.OUTPUT_DIR, "trees", args.image_type, "dl_only"),
                raw_features=None,  # 强制设为 None，关闭内部旧 Bootstrap
                raw_labels=None,    # 强制设为 None
                precomputed_distance_matrix=dist_dl_norm 
            )
            
            # --- 实验B：纯形态学 Gower 基线树 (Baseline 2) ---
            trait_baseline_dir = f"trait_baseline_{trait_suffix}"
            print(f"\n[5.2/5] 正在构建纯形态基线树 (保存至: {trait_baseline_dir})...")
            build_phylogenetic_trees(
                trait_final_matrix.values, 
                species_names_clean,
                methods=config.PHYLOGENY_METHODS,
                distance_metric='precomputed',
                output_dir=os.path.join(config.OUTPUT_DIR, "trees", args.image_type, trait_baseline_dir),
                raw_features=None,  # 强制设为 None
                raw_labels=None,    # 强制设为 None
                precomputed_distance_matrix=dist_trait 
            )

            # --- 实验C：特征-性状 全证据融合树 (Fused Tree) ---
            fused_tree_dir = f"fused_tree_{trait_suffix}"
            print(f"\n[5.3/5] 正在构建特征-性状融合树 (保存至: {fused_tree_dir})...")
            build_phylogenetic_trees(
                dl_matrix,               
                species_names_clean,
                methods=config.PHYLOGENY_METHODS,
                distance_metric='precomputed',
                output_dir=os.path.join(config.OUTPUT_DIR, "trees", args.image_type, fused_tree_dir),
                raw_features=None,  # 强制设为 None
                raw_labels=None,    # 强制设为 None
                precomputed_distance_matrix=matrix_fused 
            )
            
            # --- 新增的正确 Bootstrap 调用逻辑 ---
            print(f"\n[5.4/5] 正在执行多模态融合特征的 Bootstrap 检验...")
            from phylogeny import bootstrap_consensus_tree, save_tree_newick, visualize_tree
            
            output_fused_dir = os.path.join(config.OUTPUT_DIR, "trees", args.image_type, fused_tree_dir)
            for method in config.PHYLOGENY_METHODS:
                print(f"计算 {method.upper()} 树的 Bootstrap 支持率...")
                consensus_tree = bootstrap_consensus_tree(
                    dl_features=dl_matrix, 
                    trait_df=trait_final_matrix, 
                    species_names=species_names_clean, 
                    current_weights=current_weights,
                    method=method, 
                    n_bootstraps=100
                )
                
                # 保存共识树
                cons_path = os.path.join(output_fused_dir, f"tree_{method}_consensus.newick")
                save_tree_newick(consensus_tree, species_names_clean, cons_path)
                
                # 可视化带有支持率的共识树
                cons_viz_path = os.path.join(output_fused_dir, f"tree_{method}_consensus.pdf")
                visualize_tree(consensus_tree, species_names_clean, f"{method} Bootstrap Consensus", cons_viz_path)
            print("\n✅ 多模态建树与 Bootstrap 检验完成！")
        else:
            print(f"警告：未找到表格文件 '{trait_path}'，将仅使用深度学习特征建树。")
        # ==================== 矩阵融合法结束 ====================

        # ==================== 安全锁开始：只在 extract 和 full 下执行文件写入 ====================
        if args.mode in ['extract', 'full']:
            import pandas as pd
            trait_columns = [f"Trait_{i+1}" for i in range(species_features.shape[1])]
            
            traits_df = pd.DataFrame(
                species_features, 
                index=species_names_clean, 
                columns=trait_columns
            )
            
            traits_csv_path = os.path.join(
                config.OUTPUT_DIR, 
                "features", 
                f"{args.image_type}_{config.MODEL_TYPE}_continuous_traits.csv"
            )
            traits_df.to_csv(traits_csv_path)
            print(f"✓ 连续型性状特征矩阵已保存至: {traits_csv_path}")
            
            traits_nex_path = os.path.join(
                config.OUTPUT_DIR, 
                "features", 
                f"{args.image_type}_{config.MODEL_TYPE}_continuous_traits.nex"
            )
            safe_species_names = [str(name).replace(' ', '_') for name in species_names_clean]
            numpy_to_nexus_file(species_features, safe_species_names, traits_nex_path)
            print(f"✓ 连续型性状 Nexus 文件已保存至: {traits_nex_path}")
            
            detect_outliers(features, labels, image_paths, species_names, config.OUTPUT_DIR)
            
            if config.SAVE_FEATURES:
                feature_path = os.path.join(
                    config.OUTPUT_DIR, 
                    "features", 
                    f"{args.image_type}_{config.MODEL_TYPE}_features.npz"
                )
                save_features(features, labels, species_names, feature_path)
        # ==================== 安全锁结束 ====================

        print("\n可视化特征分布...")
        tsne_path = os.path.join(
            config.OUTPUT_DIR, 
            "figures", 
            f"{args.image_type}_{config.MODEL_TYPE}_tsne.pdf"
        )
        visualize_features(features, labels, species_names, tsne_path)
        # ======= 新增：生成高级交互式网页 =======
        from utils import visualize_tsne_interactive_html
        tsne_html_path = os.path.join(
            config.OUTPUT_DIR, 
            "figures", 
            f"{args.image_type}_{config.MODEL_TYPE}_interactive_tsne.html"
        )
        visualize_tsne_interactive_html(features, labels, image_paths, species_names, tsne_html_path, max_images=600)
        # =======================================
        # ======= 新增：绘制带图片的散点图 =======
        from utils import visualize_tsne_with_images
        tsne_images_path = os.path.join(
            config.OUTPUT_DIR, 
            "figures", 
            f"{args.image_type}_{config.MODEL_TYPE}_tsne_with_images.pdf"
        )
        visualize_tsne_with_images(features, labels, image_paths, species_names, tsne_images_path, max_images=400)
        # =======================================
        
        if args.mode in ['phylogeny', 'full']:
            print("\n[5/5] 构建系统发育树...")
            
            distance_matrix = calculate_distance_matrix(
                species_features, 
                metric='euclidean'
            )
            
            dist_matrix_path = os.path.join(
                config.OUTPUT_DIR,
                "figures",
                f"{args.image_type}_{config.MODEL_TYPE}_distance_matrix.pdf"
            )
            plot_distance_matrix(distance_matrix, species_names_clean, dist_matrix_path)
            
            print("\n生成实验结果图...")
            
            dist_dist_path = os.path.join(config.OUTPUT_DIR, "figures", f"{args.image_type}_{config.MODEL_TYPE}_distance_distribution.pdf")
            plot_distance_distribution(distance_matrix, dist_dist_path)
            
            corr_matrix_path = os.path.join(config.OUTPUT_DIR, "figures", f"{args.image_type}_{config.MODEL_TYPE}_feature_correlation.pdf")
            plot_feature_correlation(species_features, species_names_clean, corr_matrix_path)
            
            feature_comp_path = os.path.join(config.OUTPUT_DIR, "figures", f"{args.image_type}_{config.MODEL_TYPE}_species_feature_comparison.pdf")
            plot_species_feature_comparison(species_features, species_names_clean, feature_comp_path)
            
            dendrogram_path = os.path.join(config.OUTPUT_DIR, "figures", f"{args.image_type}_{config.MODEL_TYPE}_clustering_dendrogram.pdf")
            plot_clustering_dendrogram(distance_matrix, species_names_clean, dendrogram_path)
            
            feature_stats_path = os.path.join(config.OUTPUT_DIR, "figures", f"{args.image_type}_{config.MODEL_TYPE}_feature_statistics.pdf")
            plot_feature_statistics(species_features, species_names_clean, feature_stats_path)
            
            
            print("\n" + "=" * 60)
            print("完成！")
            print("=" * 60)
            print(f"特征文件: {feature_path if config.SAVE_FEATURES and args.mode != 'phylogeny' else '未保存或为本地读取'}")
            print(f"系统发育树: {os.path.join(config.OUTPUT_DIR, 'trees', args.image_type)}")
            print(f"可视化结果: {os.path.join(config.OUTPUT_DIR, 'figures')}")
            print("=" * 60)
        else:
            print("\n跳过系统发育树构建")
    else:
        print("\n跳过特征提取和系统发育树构建")

if __name__ == '__main__':
    main()