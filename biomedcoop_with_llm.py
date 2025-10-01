import torch
import torch.nn as nn
import torch.nn.functional as F
from open_clip.src.open_clip import create_model_from_pretrained, get_tokenizer


class PromptLearner(nn.Module):
    """
    EXACT BiomedCoOp Prompt Learner with LLM integration
    """
    def __init__(self, cfg, classnames, clip_model, llm_templates):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg['n_ctx']
        ctx_init = cfg['ctx_init']
        dtype = clip_model.text.transformer.dtype
        ctx_dim = 768
        
        self.tokenizer = get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        
        # Initialize learnable context
        if ctx_init and n_ctx == 4:
            ctx_init = ctx_init.replace("_", " ")
            prompt = self.tokenizer(ctx_init)
            with torch.no_grad():
                embedding = clip_model.text.transformer.embeddings.word_embeddings(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        
        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context tokens: {n_ctx}")
        
        # LEARNABLE PARAMETERS
        self.ctx = nn.Parameter(ctx_vectors)
        
        # Prepare prompts
        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(self.tokenizer(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([self.tokenizer(p) for p in prompts])
        
        # IMPORTANT: Precompute frozen embeddings from LLM prompts
        clip_model_temp, _ = create_model_from_pretrained(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        )
        clip_model_temp = clip_model_temp.float().eval().cuda()
        
        with torch.no_grad():
            embedding = clip_model.text.transformer.embeddings.word_embeddings(tokenized_prompts).type(dtype)
            self.ZS_image_encoder = clip_model_temp.visual
            
            # Precompute LLM prompt embeddings (SCCM & KDSP)
            all_teacher_features = []
            for i in range(cfg['n_prompts']):
                x_tokenized = torch.cat([
                    self.tokenizer(llm_templates[classname][i]) 
                    for classname in classnames
                ])
                text_features = clip_model_temp.encode_text(x_tokenized.cuda())
                all_teacher_features.append(text_features.unsqueeze(1))
            
            self.fixed_embeddings = torch.cat(all_teacher_features, dim=1)
        
        # Store fixed tokens
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])
        
        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
    
    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        
        prompts = torch.cat([
            self.token_prefix,
            ctx,
            self.token_suffix
        ], dim=1)
        
        return prompts


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.model = clip_model
        self.dtype = clip_model.text.transformer.dtype
    
    def forward(self, prompts, tokenized_prompts):
        x = self.model.encode_text(prompts, True, tokenized_prompts)
        return x


class BiomedCoOp(nn.Module):
    """
    EXACT BiomedCoOp implementation with LLM prompts
    Three losses: CE + SCCM + KDSP
    """
    def __init__(self, cfg, classnames, clip_model, llm_templates):
        super().__init__()
        self.prompt_learner = PromptLearner(cfg, classnames, clip_model, llm_templates)
        self.cfg = cfg
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.text.transformer.dtype
        self.n_cls = len(classnames)
    
    def forward(self, image, label=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()
        
        prompts = self.prompt_learner()
        
        # Encode
        text_features = self.text_encoder(prompts, tokenized_prompts)
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # Logits
        logits = logit_scale * image_features @ text_features.t()
        
        if self.prompt_learner.training:
            # === LOSS 1: Cross-Entropy ===
            loss_ce = F.cross_entropy(logits, label)
            
            # === LOSS 2: SCCM (Semantic Consistency) ===
            fixed_embeddings = self.prompt_learner.fixed_embeddings
            fixed_embeddings = fixed_embeddings / fixed_embeddings.norm(dim=-1, keepdim=True)
            fixed_embeddings_mean = fixed_embeddings.mean(dim=1)
            fixed_embeddings_mean = fixed_embeddings_mean / fixed_embeddings_mean.norm(dim=-1, keepdim=True)
            
            loss_mse = torch.nn.MSELoss()
            loss_sccm = loss_mse(text_features, fixed_embeddings_mean.cuda())
            loss_sccm = loss_sccm * self.cfg['sccm_lambda']
            
            # === LOSS 3: KDSP (Knowledge Distillation with Selective Prompting) ===
            with torch.no_grad():
                zero_shot_features = self.prompt_learner.ZS_image_encoder(image.type(self.dtype))
                zero_shot_features = zero_shot_features / zero_shot_features.norm(dim=-1, keepdim=True)
                
                # Compute scores for each LLM prompt
                scores = []
                for i in range(fixed_embeddings.shape[1]):
                    temp_logits = logit_scale * image_features @ fixed_embeddings[:, i, :].cuda().t()
                    max_logits = torch.max(temp_logits, dim=1).values
                    sp = torch.mean(max_logits)
                    scores.append(sp.item())
                
                # MAD-based outlier detection
                s_bar = torch.median(torch.tensor(scores))
                d_bar = torch.median(torch.abs(torch.tensor(scores) - s_bar))
                z = (torch.tensor(scores) - s_bar) / d_bar
                tau = self.cfg['tau']
                mask = torch.abs((z - torch.mean(z)) / torch.std(z)) <= tau
                
                # Select non-outlier prompts
                selected_embeddings = fixed_embeddings[:, mask].mean(dim=1)
                selected_embeddings = selected_embeddings / selected_embeddings.norm(dim=-1, keepdim=True)
                
                zero_shot_logits = logit_scale * zero_shot_features.cuda() @ selected_embeddings.cuda().t()
            
            loss_kdsp = F.kl_div(
                F.log_softmax(logits, dim=1),
                F.log_softmax(zero_shot_logits, dim=1),
                reduction='sum',
                log_target=True
            ) / logits.numel()
            loss_kdsp = loss_kdsp * self.cfg['kdsp_lambda']
            
            return logits, loss_ce, loss_sccm, loss_kdsp
        else:
            return logits