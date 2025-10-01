from biomedcoop_with_llm import BiomedCoOp
from trainers.prompt_templates import BIOMEDCOOP_TEMPLATES
from open_clip.src.open_clip import create_model_from_pretrained

# Configuration
cfg = {
    'n_ctx': 4,
    'ctx_init': 'a photo of a',
    'n_prompts': 50,
    'sccm_lambda': 0.5,
    'kdsp_lambda': 0.5,
    'tau': 1.25
}

# Load BiomedCLIP
clip_model, _ = create_model_from_pretrained(
    'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
)
clip_model = clip_model.cuda().float()

# Your classes
classnames = ["AKIEC", "BCC", "MEL"]

# Create model with LLM prompts
model = BiomedCoOp(cfg, classnames, clip_model, BIOMEDCOOP_TEMPLATES).cuda()

# Train
optimizer = torch.optim.SGD(model.prompt_learner.parameters(), lr=0.0025)

for epoch in range(100):
    for images, labels in train_loader:
        images, labels = images.cuda(), labels.cuda()
        
        logits, loss_ce, loss_sccm, loss_kdsp = model(images, labels)
        loss = loss_ce + loss_sccm + loss_kdsp
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()