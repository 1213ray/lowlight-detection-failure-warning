# 用 R 重做 02 的主要統計，和 Python 結果核對。2026/11/30 執行，輸出在「結果/表/R核對_輸出.txt」。
# 這台電腦的應用程式控制會擋下從 CRAN 下載的套件 DLL（lme4、pROC），所以：
#   混合效果邏輯斯迴歸用 R 內建的 mgcv（隨機截距寫成 s(image, bs = "re")）
#   AUROC 用 Mann-Whitney 公式自己算
# 混合模型最花時間，放在最後；全部 7,354 張影像各一個隨機截距時 mgcv 跑超過一小時，所以只用測試集。
# 用法：在「結果/表」資料夾執行 Rscript ../../程式/R核對.R
suppressMessages(library(mgcv))
obj <- read.csv("R_物體.csv", stringsAsFactors = TRUE)
img <- read.csv("R_影像.csv", stringsAsFactors = TRUE)
obj$light <- relevel(obj$light, "Ambient"); img$light <- relevel(img$light, "Ambient")
obj$image <- factor(obj$image)

cat("== 1. 影像層級：失敗 ~ 光線 + 室內外 + log(標註數)（Python：Low OR 2.806、Screen 2.322）==\n")
g <- glm(fail ~ light + inout + log_ngt, family = binomial, data = img)
cg <- summary(g)$coefficients
print(round(cbind(OR = exp(cg[-1, 1]), p = cg[-1, 4]), 4))

cat("\n== 2. 光線 × 室內外交互作用（6 種光線；Python：概似比 26.85，自由度 5）==\n")
six <- c("Ambient", "Low", "Object", "Single", "Strong", "Weak")
s6 <- droplevels(img[img$light %in% six, ])
f0 <- glm(fail ~ light + inout + log_ngt, family = binomial, data = s6)
f1 <- glm(fail ~ light * inout + log_ngt, family = binomial, data = s6)
print(anova(f0, f1, test = "LRT"))
cat("召回率二因子 ANOVA（第二型；Python：交互作用 F = 8.39）：\n")
op <- options(contrasts = c("contr.sum", "contr.poly"))
print(car::Anova(lm(recall ~ light * inout, data = s6), type = 2))
options(op)

cat("\n== 3. 預警器 AUROC（測試集；Python：影像品質 0.571／0.559、模型訊號 0.821／0.809）==\n")
auc <- function(y, s) { r <- rank(s); n1 <- sum(y == 1); n0 <- sum(y == 0); (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
pr <- read.csv("R_預測.csv")
te <- pr[pr$split == "test", ]
for (k in c("q_lr", "q_gb", "m_lr", "m_gb", "c_lr", "c_gb", "l_lr", "l_gb"))
  cat(sprintf("%-5s %.4f\n", k, auc(te$fail, te[[k]])))
cat("q = 影像品質、m = 模型訊號、c = 合併、l = 光線標籤；lr = 邏輯斯、gb = 梯度提升\n")

cat("\n== 4. 物體層級：混合效果邏輯斯迴歸（隨機截距：影像；只用測試集 2,558 張）==\n")
cat("Python 用 GEE（母體平均、全部影像；Low 0.319、Twilight 1.798、log_area 3.637）；\n")
cat("混合模型是同一張影像內的勝算比，通常離 1 更遠，方向應相同\n")
ot <- droplevels(obj[obj$split == "test", ])
m <- bam(det ~ light + inout + log_area + cls + s(image, bs = "re"), family = binomial, data = ot, method = "fREML")
s <- summary(m)$p.table
keep <- grepl("^light|^inout|log_area", rownames(s))
or <- exp(cbind(OR = s[keep, 1], lo = s[keep, 1] - 1.96 * s[keep, 2], hi = s[keep, 1] + 1.96 * s[keep, 2]))
p <- s[keep, 4]
print(round(cbind(or, p = p, p_holm = p.adjust(p, "holm")), 4))
cat("隨機截距的變異成分（標準差，logit 尺度）：\n")
print(gam.vcomp(m))
