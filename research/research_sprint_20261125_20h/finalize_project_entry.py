"""Install the completed current-project entry while retaining the old README."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'output/research_sprint_20261125_20h'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    stats=read(HERE/'design/FINAL_STATISTICS.json');report=read(OUT/'REPORT_BUILD.json')
    assert stats['status']=='COMPLETE_FIXED_CONFIRMATION_STATISTICS'
    assert report['status']=='COMPLETE_REPORT_FROM_REAL_FROZEN_RESULTS'
    assert read(OUT/'PACKAGE_RUNTIME_VALIDATION.json')['status']=='PASS_EXTRACTED_PROJECT_RUNTIME_VALIDATION'
    path=ROOT/'README.md';old=path.read_text(encoding='utf8')
    marker='<!-- research_sprint_20261125_20h current entry -->'
    if marker in old:raise ValueError('Current project entry already installed')
    backup=HERE/'HISTORICAL_ROOT_README.txt';assert not backup.exists();backup.write_text(old,encoding='utf8')
    p=stats['primary_comparison'];m=stats['final_model_choice']
    decision='通过预定采用规则，采用 E' if m['candidate_adopted'] else '未通过全部预定采用条件，保留开发集选定的强参照'
    head=f'''{marker}
# 随机信号分析研究项目：红外降水类型组成与微波监督

本轮已完成：训练期引入微波教师，检验更宽监督范围是否改善部署时仅用红外与几何信息的降水类型组成估计。训练为 107 个风暴，开发为 20 个已暴露风暴，新确认包含 **{stats['new_storms']} 个风暴、{stats['new_passes']} 次过境**。

- [完整中文研究报告](output/research_sprint_20261125_20h/完整研究项目.html)
- [英文论文稿与研究图](output/research_sprint_20261125_20h/Research_Manuscript.pdf)
- [可运行完整项目 ZIP](output/research_sprint_20261125_20h/完整研究Project.zip)
- [使用与复现说明](research/research_sprint_20261125_20h/PROJECT_GUIDE.txt)
- [冻结的完整统计](research/research_sprint_20261125_20h/design/FINAL_STATISTICS.json)

主候选 E 的径向组成误差差值为 {p['mean_difference']:+.6f}，95% 风暴配对区间 [{p['CI95'][0]:+.6f}, {p['CI95'][1]:+.6f}]；{decision}。默认模型为 **{m['config']}，epoch {m['epoch']}**，三个种子概率等权。解释与完整对照以报告为准，额外探索不改变主采用规则。

在项目根目录用已安装的研究环境运行真实红外样例：

```powershell
& '.venv-sam31/Scripts/python.exe' -B 'research/research_sprint_20261125_20h/infer_project.py' --input 'research/research_sprint_20261125_20h/sample/sample_ir_input.npz' --output 'predictions/sample.npz' --device cpu
```

输入为预处理好的 22 通道张量；普通图片不能直接代入。输出与评价网格为 16 km，数值细网格不代表独立细尺度真值。样例推理不读取微波或参考标签。ZIP 已在独立解压目录通过文件完整性、推理和独立数值复算检查。

下方保留原检测、时序勾画和发展预测阶段的说明；其中“当前”“最新”均指该历史阶段。其测试数字不与本轮新确认结果合并。

---

'''
    path.write_text(head+old,encoding='utf8')
    receipt=dict(status='CURRENT_ENTRY_INSTALLED_HISTORY_RETAINED',UTC=datetime.now(timezone.utc).isoformat(),historical_content_sha256=sha(backup),updated_readme_sha256=sha(path),statistics_sha256=sha(HERE/'design/FINAL_STATISTICS.json'))
    (OUT/'PROJECT_ENTRY_UPDATE.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
