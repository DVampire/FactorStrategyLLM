from mmengine.registry import Registry

DOWNLOADER = Registry("downloader", locations=["src.download"])
PROCESSOR = Registry("processor", locations=["src.process"])

TOOL = Registry("tool", locations=["src.tool"])