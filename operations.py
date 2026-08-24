import torch
import torch.nn as nn
import torch.nn.functional as F
from util import get_regularizer

class Projection(nn.Module):
    # def __init__(self, entity_dim, logic_type, regularizer_setting):
    def __init__(
            self,
            nrelation,
            entity_dim,
            logic_type,
            regularizer_setting,
            relation_dim,
            projection_dim,
            num_layers,
            projection_type,
            num_rel_base,  # for 'rtransform'
            ntimestamp=None,  # for TKG: number of timestamps
            projection_mode='TFQE-Simple',  # 'TFQE-Simple', 'TFQE-Complex', or 'original'
            static_mode=False,  # True: 纯静态实验，屏蔽所有时间参数的影响
            # TFQE 消融实验开关
            complex_avg_fusion=False,   # Complex 两路融合取 0.5/0.5 平均，不用时态注意力
            complex_path2_only=False,   # Complex 只走路径2（拼接矩阵分路），忽略路径1
            no_base_decomp_complex=False,  # Complex 无基分解：每个关系/时间直接存独立矩阵/偏置
            no_base_decomp_simple=False,   # Simple 无基分解：每个关系/时间直接存独立矩阵/偏置
    ):
        super(Projection, self).__init__()
        self.logic = logic_type

        # # temporary testing
        # regularizer_setting = {
        #         'type': 'sigmoid',
        #     }

        self.regularizer = get_regularizer(regularizer_setting, entity_dim, neg_input_possible=True)
        # for projection
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.projection_type = projection_type
        self.ntimestamp = ntimestamp
        self.projection_mode = projection_mode  # 'TFQE-Simple' for TKG, 'original' for static KG
        self.nrelation = nrelation
        self.static_mode = static_mode  # 纯静态模式开关

        # TFQE 消融开关缓存
        self.complex_avg_fusion = complex_avg_fusion
        self.complex_path2_only = complex_path2_only
        self.no_base_decomp_complex = no_base_decomp_complex
        self.no_base_decomp_simple = no_base_decomp_simple

        # 为 Simple/Complex 分别判定是否启用独立矩阵（无基分解）
        # - Simple 在 projection_mode=TFQE-Simple 时受 no_base_decomp_simple 控制
        # - Complex 在 projection_mode=TFQE-Complex 时受 no_base_decomp_complex 控制
        self._simple_no_base = (projection_mode == 'TFQE-Simple' and no_base_decomp_simple) or (
            projection_mode == 'TFQE-Complex' and no_base_decomp_complex
        )  # Complex 路径1（r1/t1）与 Simple 用同一类权重，所以 Complex 无基分解 = 路径1也无基分解
        self._complex_no_base = projection_mode == 'TFQE-Complex' and no_base_decomp_complex

        self.dual = regularizer_setting['dual']


        # mlp
        if projection_type == 'mlp':
            self.relation_embedding = nn.Parameter(torch.zeros(nrelation, self.entity_dim))  # same dim
            nn.init.uniform_(tensor=self.relation_embedding, a=0, b=1)
            
            # For TKG: time embedding
            if ntimestamp is not None and projection_mode == 'TFQE-Simple':
                self.time_embedding = nn.Parameter(torch.zeros(ntimestamp, self.entity_dim))
                nn.init.uniform_(tensor=self.time_embedding, a=0, b=1)

            # mlp
            self.hidden_dim = projection_dim
            self.num_layers = num_layers
            self.layer1 = nn.Linear(self.entity_dim + self.relation_dim, self.hidden_dim)  # 1st layer
            self.layer0 = nn.Linear(self.hidden_dim, self.entity_dim)  # final layer
            for nl in range(2, num_layers + 1):
                setattr(self, "layer{}".format(nl), nn.Linear(self.hidden_dim, self.hidden_dim))
            for nl in range(num_layers + 1):
                nn.init.xavier_uniform_(getattr(self, "layer{}".format(nl)).weight)
        elif projection_type == 'rtransform':
            n_base = num_rel_base
            if not self.dual:
                self.hidden_dim = entity_dim
                d = self.hidden_dim

                # =============================================================
                # Simple 侧参数（对应 Simple 的关系/时间 & Complex 路径1的 r1/t1）
                # =============================================================
                if ntimestamp is not None and projection_mode in ['TFQE-Simple', 'TFQE-Complex']:
                    if not self._simple_no_base:
                        # ---------- 基分解（默认形式） ----------
                        # 完整 d×d 基矩阵 + 共享基向量 bias
                        self.base_full = nn.Parameter(torch.zeros(n_base, d, d))
                        self.bias = nn.Parameter(torch.zeros(n_base, d))
                        # Simple_r / Complex_r1: 关系基权重
                        self.rel_att = nn.Parameter(torch.zeros(nrelation, n_base))
                        # Simple_t / Complex_t1: 时间基权重
                        self.time_att = nn.Parameter(torch.zeros(ntimestamp, n_base))
                        # 初始化
                        torch.nn.init.orthogonal_(self.base_full)
                        torch.nn.init.xavier_normal_(self.bias)
                        torch.nn.init.xavier_normal_(self.rel_att)
                        torch.nn.init.xavier_normal_(self.time_att)
                    else:
                        # ---------- 无基分解（消融：每个关系/时间直接一套 d×d 矩阵+偏置） ----------
                        self.rel_matrix = nn.Parameter(torch.zeros(nrelation, d, d))
                        self.rel_bias_vec = nn.Parameter(torch.zeros(nrelation, d))
                        self.time_matrix = nn.Parameter(torch.zeros(ntimestamp, d, d))
                        self.time_bias_vec = nn.Parameter(torch.zeros(ntimestamp, d))
                        # 初始化：直接按矩阵维度做正交 / Xavier
                        for i in range(nrelation):
                            torch.nn.init.orthogonal_(self.rel_matrix[i])
                        torch.nn.init.xavier_normal_(self.rel_bias_vec)
                        for i in range(ntimestamp):
                            torch.nn.init.orthogonal_(self.time_matrix[i])
                        torch.nn.init.xavier_normal_(self.time_bias_vec)

                    # =============================================================
                    # Complex 额外参数（路径2：r2|t2 半宽拼接 + 末尾独立 t3）
                    # =============================================================
                    if projection_mode == 'TFQE-Complex':
                        # ---- 时态融合权重（无论基分解与否都保留；当 complex_avg_fusion=True 时 forward 中直接写 0.5） ----
                        self.temp_w = nn.Parameter(torch.zeros(n_base if not self._complex_no_base else 1))
                        nn.init.uniform_(self.temp_w, a=-1e-2, b=1e-2)

                        if not self._complex_no_base:
                            # ---------- 基分解（默认形式） ----------
                            # 半宽 d×(d/2) 基矩阵
                            self.base_half = nn.Parameter(torch.zeros(n_base, d, d // 2))
                            # r2/t2 独立权重
                            self.r2_att = nn.Parameter(torch.zeros(nrelation, n_base))
                            self.t2_att = nn.Parameter(torch.zeros(ntimestamp, n_base))
                            self.t3_att = nn.Parameter(torch.zeros(ntimestamp, n_base))
                            torch.nn.init.orthogonal_(self.base_half)
                            torch.nn.init.xavier_normal_(self.r2_att)
                            torch.nn.init.xavier_normal_(self.t2_att)
                            torch.nn.init.xavier_normal_(self.t3_att)
                        else:
                            # ---------- 无基分解（消融：r2/t2 各存独立的半宽矩阵；t3 存独立 d×d 矩阵） ----------
                            # r2 / t2 各自 [nrelation, d, d//2] 和 [ntimestamp, d, d//2]
                            self.r2_half_matrix = nn.Parameter(torch.zeros(nrelation, d, d // 2))
                            self.t2_half_matrix = nn.Parameter(torch.zeros(ntimestamp, d, d // 2))
                            self.r2_bias_vec = nn.Parameter(torch.zeros(nrelation, d))
                            self.t2_bias_vec = nn.Parameter(torch.zeros(ntimestamp, d))
                            # t3 独立 d×d 完整矩阵
                            self.t3_matrix = nn.Parameter(torch.zeros(ntimestamp, d, d))
                            self.t3_bias_vec = nn.Parameter(torch.zeros(ntimestamp, d))
                            for i in range(nrelation):
                                torch.nn.init.orthogonal_(self.r2_half_matrix[i])
                            torch.nn.init.xavier_normal_(self.r2_bias_vec)
                            for i in range(ntimestamp):
                                torch.nn.init.orthogonal_(self.t2_half_matrix[i])
                                torch.nn.init.orthogonal_(self.t3_matrix[i])
                            torch.nn.init.xavier_normal_(self.t2_bias_vec)
                            torch.nn.init.xavier_normal_(self.t3_bias_vec)
                else:
                    # Original static KG mode（沿用原始实现，不做消融）
                    self.rel_base = nn.Parameter(torch.zeros(n_base, self.hidden_dim, self.hidden_dim))
                    self.rel_bias = nn.Parameter(torch.zeros(n_base, self.hidden_dim))
                    self.rel_att = nn.Parameter(torch.zeros(nrelation, n_base))
                    torch.nn.init.orthogonal_(self.rel_base)
                    torch.nn.init.xavier_normal_(self.rel_bias)
                    torch.nn.init.xavier_normal_(self.rel_att)

                self.norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)

            else:
                self.hidden_dim = entity_dim//2

                # for property vals
                self.rel_base1 = nn.Parameter(torch.randn(n_base, self.hidden_dim, self.hidden_dim))
                nn.init.uniform_(self.rel_base1, a=0, b=1e-2)
                self.rel_bias1 = nn.Parameter(torch.zeros(nrelation, self.hidden_dim))
                self.rel_att1 = nn.Parameter(torch.randn(nrelation, n_base))
                self.norm1 = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)

                # for property weights
                self.rel_base2 = nn.Parameter(torch.randn(n_base, self.hidden_dim, self.hidden_dim))
                nn.init.uniform_(self.rel_base2, a=0, b=1e-2)
                self.rel_bias2 = nn.Parameter(torch.zeros(nrelation, self.hidden_dim))
                self.rel_att2 = nn.Parameter(torch.randn(nrelation, n_base))
                self.norm2 = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        elif projection_type == 'transe':
            self.hidden_dim = entity_dim
            self.rel_trans = nn.Parameter(torch.zeros(nrelation, self.hidden_dim))
            self.rel_bias = nn.Parameter(torch.zeros(nrelation, self.hidden_dim))
            torch.nn.init.xavier_normal_(self.rel_trans)
            torch.nn.init.xavier_normal_(self.rel_bias)
            self.norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
            
            # For TKG: time translation
            if ntimestamp is not None and projection_mode == 'TFQE-Simple':
                self.time_trans = nn.Parameter(torch.zeros(ntimestamp, self.hidden_dim))
                self.time_bias = nn.Parameter(torch.zeros(ntimestamp, self.hidden_dim))
                torch.nn.init.xavier_normal_(self.time_trans)
                torch.nn.init.xavier_normal_(self.time_bias)

        # 纯静态实验：将所有时间参数置零并冻结，确保时间维度对结果没有任何贡献
        if self.static_mode:
            self._apply_static_mode_init()

    def _apply_static_mode_init(self):
        """静态模式下，将所有时间相关嵌入置为全零并冻结梯度。"""
        time_param_names = [
            'time_embedding',      # mlp
            'time_att',            # rtransform Simple/Complex 基分解版
            't2_att', 't3_att',    # rtransform Complex 基分解版
            'time_trans', 'time_bias',  # transe
            # ---- 无基分解（消融）版的时间参数 ----
            'time_matrix', 'time_bias_vec',   # Simple/Complex 路径1 无基分解版
            't2_half_matrix', 't2_bias_vec',  # Complex 路径2 r2|t2 无基分解版
            't3_matrix', 't3_bias_vec',       # Complex 路径2 末尾 t3 无基分解版
        ]
        for name in time_param_names:
            param = getattr(self, name, None)
            if param is not None and isinstance(param, nn.Parameter):
                with torch.no_grad():
                    param.zero_()
                param.requires_grad = False

    def forward(self, e_embedding, rid, tid=None, is_time=False):
        """
        Forward pass for projection.
        For TKG (TFQE-Simple mode):
          - Call with is_time=False: relation projection (rid is relation ID)
          - Call with is_time=True: time projection (rid is timestamp ID, indexed into time_att)
        Each call does: base composition -> norm -> regularizer, just like FuzzQE.

        纯静态模式(static_mode=True):
          - 任何 is_time=True 的调用直接返回 e_embedding（时间投影为恒等映射，不改变表示）
          - TFQE-Complex 中 tid 相关的路径退化为只做关系建模（忽略 t1/t2/t3，dynamic_score=0 使其只走静态路径）
          - mlp / transe 中 tid 分支被跳过
        """
        # 静态模式：所有时间投影直接恒等，不改变 embedding
        if self.static_mode and is_time:
            return e_embedding

        if self.projection_type == 'mlp':
            r_embedding = torch.index_select(self.relation_embedding, dim=0, index=rid)
            x = torch.cat([e_embedding, r_embedding], dim=-1)
            for nl in range(1, self.num_layers + 1):
                x = F.relu(getattr(self, "layer{}".format(nl))(x))
            x = self.layer0(x)
            x = self.regularizer(x)

            # TFQE-Simple: apply time projection after relation projection（静态模式下跳过）
            if (not self.static_mode) and tid is not None and self.projection_mode == 'TFQE-Simple' and self.ntimestamp is not None:
                t_embedding = torch.index_select(self.time_embedding, dim=0, index=tid)
                x = torch.cat([x, t_embedding], dim=-1)
                for nl in range(1, self.num_layers + 1):
                    x = F.relu(getattr(self, "layer{}".format(nl))(x))
                x = self.layer0(x)
                x = self.regularizer(x)
            return x

        if self.projection_type == 'rtransform':
            if not self.dual:
                # TFQE-Simple or TFQE-Complex path
                if self.ntimestamp is not None and self.projection_mode in ['TFQE-Simple', 'TFQE-Complex']:
                    if self.projection_mode == 'TFQE-Simple' or (self.projection_mode == 'TFQE-Complex' and tid is None):
                        # 单步投影调用：
                        #   - Simple 模式：关系和时间各调用一次 (fuzzyreasoning 中已拆成两次)
                        #     其中 is_time=True 的分支已在函数开头被静态模式短路为恒等映射
                        #   - Complex 路径1内部的 r1/t1 级联，也会走这里
                        if not self._simple_no_base:
                            # ---- 基分解（默认） ----
                            att = self.time_att[rid] if is_time else self.rel_att[rid]
                            project = torch.einsum('br,rio->bio', att, self.base_full)
                            bias = torch.einsum('br,ri->bi', att, self.bias)
                            output = torch.einsum('bio,bi->bo', project, e_embedding) + bias
                        else:
                            # ---- 无基分解（消融）：直接按 ID 索引独立矩阵/偏置 ----
                            if is_time:
                                project = self.time_matrix[rid]
                                bias = self.time_bias_vec[rid]
                            else:
                                project = self.rel_matrix[rid]
                                bias = self.rel_bias_vec[rid]
                            output = torch.einsum('bio,bi->bo', project, e_embedding) + bias
                        output = self.norm(output)
                        output = self.regularizer(output)
                        return output

                    elif self.projection_mode == 'TFQE-Complex' and tid is not None:
                        # ========================================================
                        # TFQE-Complex 完整两路径融合：一次调用传 rid+tid
                        # 支持三种融合模式（按优先级排序）：
                        #   1. complex_path2_only=True → 直接 output = output2
                        #   2. complex_avg_fusion=True → output = 0.5*output1 + 0.5*output2
                        #   3. 默认 → 时态注意力 softmax 融合（原实现）
                        # ========================================================
                        d = self.hidden_dim
                        no_base = self._complex_no_base  # 本分支内部变量名，更短
                        need_path1 = (not self.complex_path2_only)

                        # --- 路径1（等效 Simple）：用完整基 / 独立矩阵，r1 后接 t1 级联 ---
                        if need_path1:
                            if not no_base:
                                r1_w = self.rel_att[rid]
                                W_r1 = torch.einsum('br,rio->bio', r1_w, self.base_full)
                                b_r1 = torch.einsum('br,ri->bi', r1_w, self.bias)
                            else:
                                W_r1 = self.rel_matrix[rid]
                                b_r1 = self.rel_bias_vec[rid]
                            output1 = torch.einsum('bio,bi->bo', W_r1, e_embedding) + b_r1
                            output1 = self.norm(output1)
                            output1 = self.regularizer(output1)
                            if not self.static_mode:
                                # 非静态：t1 级联到 r1 输出
                                if not no_base:
                                    t1_w = self.time_att[tid]
                                    W_t1 = torch.einsum('br,rio->bio', t1_w, self.base_full)
                                    b_t1 = torch.einsum('br,ri->bi', t1_w, self.bias)
                                else:
                                    W_t1 = self.time_matrix[tid]
                                    b_t1 = self.time_bias_vec[tid]
                                output1 = torch.einsum('bio,bi->bo', W_t1, output1) + b_t1
                                output1 = self.norm(output1)
                                output1 = self.regularizer(output1)
                            # 静态：t1 被跳过，output1 保持 r1 的结果不变
                        else:
                            # path2_only 模式：output1 占位即可（后面不会用到）
                            output1 = None
                            r1_w = None  # 占位，避免未定义

                        # --- 路径2：r2|t2 左右拼接 (半宽) → 取平均偏置 → 独立 t3 ---
                        if not self.static_mode:
                            if not no_base:
                                r2_w = self.r2_att[rid]
                                t2_w = self.t2_att[tid]
                                t3_w = self.t3_att[tid]
                                W_r2_half = torch.einsum('br,rio->bio', r2_w, self.base_half)
                                W_t2_half = torch.einsum('br,rio->bio', t2_w, self.base_half)
                                W_concat = torch.cat([W_r2_half, W_t2_half], dim=2)
                                b_r2 = torch.einsum('br,ri->bi', r2_w, self.bias)
                                b_t2 = torch.einsum('br,ri->bi', t2_w, self.bias)
                                b_avg = (b_r2 + b_t2) / 2
                            else:
                                W_r2_half = self.r2_half_matrix[rid]
                                W_t2_half = self.t2_half_matrix[tid]
                                W_concat = torch.cat([W_r2_half, W_t2_half], dim=2)
                                b_avg = (self.r2_bias_vec[rid] + self.t2_bias_vec[tid]) / 2
                        else:
                            # 静态模式：t2 全零 → W_t2_half=0，退化为 r2 的半宽在左、右零拼接。
                            if not no_base:
                                r2_w = self.r2_att[rid]
                                W_r2_half = torch.einsum('br,rio->bio', r2_w, self.base_half)
                                b_r2 = torch.einsum('br,ri->bi', r2_w, self.bias)
                            else:
                                W_r2_half = self.r2_half_matrix[rid]
                                b_r2 = self.r2_bias_vec[rid]
                            W_concat = torch.cat(
                                [W_r2_half, torch.zeros_like(W_r2_half, device=W_r2_half.device)],
                                dim=2
                            )
                            b_avg = b_r2  # t2 为零，平均后等价于 r2 自己

                        # 拼接层应用 + 归一化正则化
                        output2 = torch.einsum('bio,bi->bo', W_concat, e_embedding) + b_avg
                        output2 = self.norm(output2)
                        output2 = self.regularizer(output2)

                        if not self.static_mode:
                            # 独立 t3（完整基 / 独立矩阵，与路径2的 t2 完全无关）
                            if not no_base:
                                W_t3 = torch.einsum('br,rio->bio', t3_w, self.base_full)
                                b_t3 = torch.einsum('br,ri->bi', t3_w, self.bias)
                            else:
                                W_t3 = self.t3_matrix[tid]
                                b_t3 = self.t3_bias_vec[tid]
                            output2 = torch.einsum('bio,bi->bo', W_t3, output2) + b_t3
                            output2 = self.norm(output2)
                            output2 = self.regularizer(output2)
                        # 静态：t3 被跳过

                        # ===== 按消融开关选择融合方式 =====
                        if self.complex_path2_only:
                            # --- 消融 2：只走路径2（拼接矩阵分路） ---
                            return output2

                        if self.complex_avg_fusion:
                            # --- 消融 1：完全平均，不用时态融合权重 softmax ---
                            output = 0.5 * output1 + 0.5 * output2
                            return output

                        # --- 默认：时态特征注意力融合（保持原样） ---
                        if not no_base:
                            static_score = torch.sum(r1_w * r1_w * self.temp_w, dim=-1)
                            if not self.static_mode:
                                dynamic_score = torch.sum(r2_w * t2_w * self.temp_w, dim=-1)
                            else:
                                dynamic_score = torch.full_like(static_score, -1e9)
                        else:
                            # 无基分解时没有 r1_w/r2_w/t2_w 这些 att 向量，
                            # 且该分支下 temp_w 被初始化为 shape=[1] 的标量参数。
                            # 用各关系/时间的 bias 向量做内积作为融合打分，保持 [B] 标量输出：
                            #   static_score  = temp_w * (r1_bias · r1_bias)
                            #   dynamic_score = temp_w * (r2_bias · t2_bias)
                            # 如果启用了 complex_avg_fusion 或 complex_path2_only，会在前面提前 return，
                            # 所以这段 fallback 只在"无基分解 + 默认时态注意力"组合时生效，一般不会触发。
                            scalar_w = self.temp_w.view([])  # 取出标量
                            r1_bias = self.rel_bias_vec[rid]
                            static_score = scalar_w * torch.sum(r1_bias * r1_bias, dim=-1)
                            if not self.static_mode:
                                r2_bias = self.r2_bias_vec[rid]
                                t2_bias = self.t2_bias_vec[tid]
                                dynamic_score = scalar_w * torch.sum(r2_bias * t2_bias, dim=-1)
                            else:
                                dynamic_score = torch.full_like(static_score, -1e9)
                        concat_score = torch.stack([static_score, dynamic_score], dim=-1)
                        alpha = F.softmax(concat_score, dim=-1)
                        alpha_static = alpha[:, 0].unsqueeze(-1)
                        alpha_dynamic = alpha[:, 1].unsqueeze(-1)

                        output = alpha_static * output1 + alpha_dynamic * output2
                        return output
                else:
                    # Original static KG mode
                    project_r = torch.einsum('br,rio->bio', self.rel_att[rid], self.rel_base)
                    bias = torch.einsum('br,ri->bi', self.rel_att[rid], self.rel_bias)
                    output = torch.einsum('bio,bi->bo', project_r, e_embedding) + bias
                    output = self.norm(output)
                    output = self.regularizer(output)
            else:
                e_embedding1, e_embedding2 = torch.chunk(e_embedding, 2, dim=-1)
                project_r1 = torch.einsum('br,rio->bio', self.rel_att1[rid], self.rel_base1)
                bias1 = self.rel_bias1[rid]
                output1 = torch.einsum('bio,bi->bo', project_r1, e_embedding1) + bias1
                output1 = self.norm1(output1)

                project_r2 = torch.einsum('br,rio->bio', self.rel_att2[rid], self.rel_base2)
                bias2 = self.rel_bias2[rid]
                output2 = torch.einsum('bio,bi->bo', project_r2, e_embedding2) + bias2
                output2 = self.norm1(output2)

                output = torch.cat((output1, output2), dim=-1)

            output = self.regularizer(output)
            return output

        if self.projection_type == 'transe':
            r_trans = torch.index_select(self.rel_trans, dim=0, index=rid)
            r_bias = torch.index_select(self.rel_bias, dim=0, index=rid)
            output = e_embedding * r_trans + r_bias

            # TFQE-Simple: apply time projection after relation projection（静态模式下跳过）
            if (not self.static_mode) and tid is not None and self.projection_mode == 'TFQE-Simple' and self.ntimestamp is not None:
                t_trans = torch.index_select(self.time_trans, dim=0, index=tid)
                t_bias = torch.index_select(self.time_bias, dim=0, index=tid)
                output = output * t_trans + t_bias

            output = self.norm(output)
            output = self.regularizer(output)
            return output



class Conjunction(nn.Module):
    def __init__(self, entity_dim, logic_type, regularizer_setting, use_attention='False', godel_gumbel_beta=0.01):
        super(Conjunction, self).__init__()
        self.logic = logic_type
        self.regularizer = get_regularizer(regularizer_setting, entity_dim)
        self.use_attention = use_attention
        self.entity_dim = entity_dim

        if logic_type == 'godel_gumbel':
            self.godel_gumbel_beta = godel_gumbel_beta
        if use_attention:
            self.conjunction_layer1 = nn.Linear(self.entity_dim, self.entity_dim)
            # self.conjunction_layer2 = nn.Linear(self.entity_dim, self.entity_dim)
            self.conjunction_layer2 = nn.Linear(self.entity_dim, 1)  # no dimension-wise attention
            nn.init.xavier_uniform_(self.conjunction_layer1.weight)
            nn.init.xavier_uniform_(self.conjunction_layer2.weight)
        self.norm = nn.LayerNorm(entity_dim, elementwise_affine=False)

    def forward(self, embeddings):
        """
        :param embeddings: shape (# of sets, batch, dim).
        :return embeddings: shape (batch, dim)
        """
        if self.logic == 'godel':
            if self.logic == 'godel':
                # conjunction(x,y) = min{x,y}
                embeddings, _ = torch.min(embeddings, dim=0)
            elif self.logic == 'godel_gumbel':
                # soft way to compute min
                embeddings = -self.godel_gumbel_beta * torch.logsumexp(
                    -embeddings / self.godel_gumbel_beta,
                    0
                )
            return embeddings
        else:  # logic == product
            if self.logic == 'luka':
                # conjunction(x,y) = max{0, x+y-1}
                embeddings = torch.sum(embeddings, dim=0) - embeddings.shape[0] + 1
            elif self.logic == 'product':
                if not self.use_attention:
                    # conjunction(x,y) = xy
                    embeddings = torch.prod(embeddings, dim=0)
                else:
                    attention = self.get_conjunction_attention(embeddings)
                    # attention conjunction(x,y) = (x^p)*(y^q), p+q=1
                    # compute in log scale
                    epsilon = 1e-7  # avoid torch.log(0)
                    embeddings = torch.log(embeddings+epsilon)
                    embeddings = torch.exp(torch.sum(embeddings * attention, dim=0))
            embeddings = self.norm(embeddings)
            return self.regularizer(embeddings)

    def get_conjunction_attention(self, embeddings):
        layer1_act = F.relu(self.conjunction_layer1(embeddings))  # (num_conj, batch_size, 2 * dim)
        attention = F.softmax(self.conjunction_layer2(layer1_act)/torch.sqrt(self.entity_dim), dim=0)  # (num_conj, batch_size, 1)
        return attention


class Disjunction(nn.Module):
    def __init__(self, entity_dim, logic_type, regularizer_setting, godel_gumbel_beta=0.01):
        super(Disjunction, self).__init__()
        self.logic = logic_type
        self.regularizer = get_regularizer(regularizer_setting, entity_dim)

        if logic_type == 'godel_gumbel':
            self.godel_gumbel_beta = godel_gumbel_beta

        self.norm = nn.LayerNorm(entity_dim, elementwise_affine=False)


    def forward(self, embeddings):
        """
        :param embeddings: shape (# of sets, batch, dim).
        :return embeddings: shape (batch, dim)
        """
        if self.logic == 'godel':
            if self.logic == 'godel':
                # disjunction(x,y) = max{x,y}
                embeddings, _ = torch.max(embeddings, dim=0)
                return embeddings
            elif self.logic == 'godel_gumbel':
                # soft way to compute max
                embeddings = self.godel_gumbel_beta * torch.logsumexp(
                    embeddings / self.godel_gumbel_beta,
                    0
                )
            return embeddings
        else:
            if self.logic == 'luka':
                # disjunction(x,y) = min{1, x+y}
                embeddings = torch.sum(embeddings, dim=0)
            else:  # self.logic == 'product'
                # disjunction(x,y) = x+y-xy
                embeddings = torch.sum(embeddings, dim=0) - torch.prod(embeddings, dim=0)
            return self.regularizer(embeddings)


class Negation(nn.Module):
    def __init__(self, entity_dim, logic_type, regularizer_setting):
        super(Negation, self).__init__()
        self.logic = logic_type
        self.regularizer = get_regularizer(regularizer_setting, entity_dim)

    def forward(self, embeddings):
        """
        :param embeddings: shape (# of sets, batch, dim).
        :return embeddings: shape (batch, dim)
        """
        # negation(x) = 1-x
        return 1 - embeddings


