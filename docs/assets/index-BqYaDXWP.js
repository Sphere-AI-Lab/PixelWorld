(function(){const o=document.createElement("link").relList;if(o&&o.supports&&o.supports("modulepreload"))return;for(const s of document.querySelectorAll('link[rel="modulepreload"]'))d(s);new MutationObserver(s=>{for(const n of s)if(n.type==="childList")for(const p of n.addedNodes)p.tagName==="LINK"&&p.rel==="modulepreload"&&d(p)}).observe(document,{childList:!0,subtree:!0});function a(s){const n={};return s.integrity&&(n.integrity=s.integrity),s.referrerPolicy&&(n.referrerPolicy=s.referrerPolicy),s.crossOrigin==="use-credentials"?n.credentials="include":s.crossOrigin==="anonymous"?n.credentials="omit":n.credentials="same-origin",n}function d(s){if(s.ep)return;s.ep=!0;const n=a(s);fetch(s.href,n)}})();const le=[{name:"Siyuan Ma",aff:"1,2",bold:!0},{name:"Ruotian Peng",aff:"3,4"},{name:"Yuntian Wang",aff:"5,2"},{name:"YuAn Wang",aff:"2"},{name:"Yu Qi",aff:"6"},{name:"Wenqian Zhang",aff:"5"},{name:"Feiyang Liu",aff:"7"},{name:"Cheng Ye",aff:"8"},{name:"Yixuan Ye",aff:"9"},{name:"Yatian Pang",aff:"10"},{name:"Siyuan Wang",aff:"1"},{name:"Zhen Liu",aff:"5"},{name:"Yandong Wen",aff:"3"},{name:"Weiyang Liu",aff:"1",bold:!0}],ne=["¹CUHK","²ByteDance","³Westlake University","⁴ZJU","⁵CUHK-SZ","⁶NEU","⁷SCUT","⁸UCSD","⁹CSU","¹⁰NVIDIA"],I=[{id:"astra_robojudge_0041",filter:"embodied",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"RoboJudge · Case 0041",title:"Two-Handed Dragon Fruit Grasp (Figure 2)",prompt:"In a fixed robotic workspace, a rigid and physically consistent embodied robotic arm with high stability and no deformation proceeds to place the pink dragon fruit on the grey round plate.",video:"./media/astra_robojudge_0041.mp4",mode:"single",fullCodeFile:"./code/astra_robojudge_0041.py",fullCodeLines:388,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (388 lines)"},{id:"astra_rbench_0042",filter:"embodied",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"RBench · Case 0042",title:"Precision Object Manipulation & Insertion",prompt:"Instruction-conditioned robotic manipulation rollout generated directly in RGB space without robotics-specific training.",video:"./media/astra_rbench_0042.mp4",mode:"single",fullCodeFile:"./code/astra_rbench_0042.py",fullCodeLines:287,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (287 lines)"},{id:"astra_worldarena_408",filter:"embodied",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"WorldArena2 · Ep. 408",title:"Embodied Pouring & Workspace Rollout",prompt:"Instruction-conditioned container pouring rollout on WorldArena2 Track 1 (1,000 episodes).",video:"./media/astra_worldarena_408.mp4",mode:"single",codeTitle:"generate.py — Articulated Pouring Rollout",code:`# Plan tabletop approach, lift, tilt, and pour phases
for t in range(T):
    ee_pose, tilt_angle = eval_pouring_schedule(t / T)
    frame = render_articulated_arm(clean_table, arm_patches, ee_pose)
    frame = composite_tilted_container(frame, container_tex, ee_pose, tilt_angle)
    frames[t] = frame
artifact_io.save(frames, case_dir)`},{id:"sol_robojudge_0005",filter:"embodied",model:"GPT-6.2-Sol",modelTone:"sol",benchmark:"RoboJudge · Case 0005",title:"Tabletop Pick-and-Place Trajectory",prompt:"Rigid embodied robotic arm executing tabletop pick-and-place conditioned on the initial frame and instruction.",video:"./media/robojudge_demo.mp4",mode:"single",codeTitle:"generate.py — Rigid Gripper & Object Layering",code:`# Separate static background and articulated arm segments
clean_bg = inpaint_table_background(first_frame, arm_and_obj_mask)
for t in range(120):
    arm_pose, held = step_pick_place(t / 24.0)
    frames[t] = layer_back_to_front(clean_bg, arm_pose, obj_sprite, held)
artifact_io.save(frames, case_dir)`},{id:"astra_piq_0001",filter:"piq",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Physics-IQ · Case 0001",title:"Ball & Block Simultaneous Free-Fall",prompt:"Given the initial photographed frame, predict the physically accurate 5-second continuation at 720p / 24 FPS with exact pixel-identical first frame.",video:"./media/astra_piq_01.mp4",mode:"single",fullCodeFile:"./code/astra_piq_0001.py",fullCodeLines:496,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (496 lines)"},{id:"astra_piq_0019",filter:"piq",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Physics-IQ · Case 0019",title:"Uphill Rolling Ball & Apex Reversal",prompt:"Predict the deceleration, apex reversal at ~0.5 s, and downhill acceleration of a ball rolling up an inclined ramp.",video:"./media/astra_piq_19.mp4",mode:"single",fullCodeFile:"./code/astra_piq_0019.py",fullCodeLines:351,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (351 lines)"},{id:"astra_piq_0007",filter:"piq",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Physics-IQ · Case 0007",title:"Multi-Object Rigid Dynamics Continuation",prompt:"Predict 5 seconds of rigid-body contact and perspective-consistent motion from a single real-world frame.",video:"./media/astra_piq_07.mp4",mode:"single",codeTitle:"generate.py — Calibrated Pixel-Space Dynamics",code:`frames[0] = first_frame.copy()  # Exact first-frame preservation
bg = reconstruct_background(first_frame, fg_mask)
for t in range(1, 120):
    state = integrate_rigid_step(state, dt=1.0 / 24.0)
    frames[t] = composite_with_shadows(bg, sprites, state)
artifact_io.save(frames, case_dir)`},{id:"claude_piq_0001",filter:"piq",model:"Claude Opus 5.5",modelTone:"claude",benchmark:"Physics-IQ · Case 0001",title:"Cross-Model Comparison (Claude Opus 5.5)",prompt:"Same Physics-IQ scene synthesized by PixelWorld with Claude Opus 5.5 (High effort), achieving top Inverse-MSE (47.05) across all models.",video:"./media/piq_demo.mp4",mode:"single",codeTitle:"generate.py — Claude Opus 5.5 Direct RGB Rollout",code:`# Independent Python program synthesized by Claude Opus 5.5
frames[0] = first_frame.copy()
bg = sample_nearby_textures(first_frame, obj_mask)
for t in range(1, 120):
    y_ball, y_block = integrate_gravity(t / 24.0, g=g_px)
    frames[t] = render_falling_bodies(bg, ball_patch, block_patch, y_ball, y_block)
artifact_io.save(frames, case_dir)`},{id:"astra_wmle_p18",filter:"wmle",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Last Exam · P18",title:"Laser Reflection & Specular Optics",prompt:"Predict the exact reflected laser trajectory and beam-target intersection from the initial optical bench image.",video:"./media/astra_wmle_p18.mp4",mode:"single",fullCodeFile:"./code/astra_wmle_p18.py",fullCodeLines:146,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (146 lines)"},{id:"astra_wmle_p21",filter:"wmle",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Last Exam · P21",title:"Hydrostatic Equilibrium & Fluid Level",prompt:"Predict hydrostatic liquid level equilibration across connected vessels from the initial frame.",video:"./media/astra_wmle_p21.mp4",mode:"single",codeTitle:"generate.py — Hydrostatic Pressure Equilibration",code:`# Integrate damped communicating-vessels oscillation to equilibrium level
for t in range(120):
    h1, h2 = step_communicating_vessels(h1, h2, dt=1 / 24.0, damping=0.45)
    frames[t] = render_liquid_columns(clean_bg, vessel_masks, h1, h2)
artifact_io.save(frames, case_dir)`},{id:"astra_wmle_p14",filter:"wmle",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Last Exam · P14",title:"Calibrated Mechanics & Rigid Motion",prompt:"Predict quantitative mechanical motion on the calibrated 1344×768 World Models’ Last Exam canvas.",video:"./media/astra_wmle_p14.mp4",mode:"single",codeTitle:"generate.py — Calibrated 1344×768 Simulation",code:`# Sub-stepped rigid-body integration at 16 substeps per frame
for t in range(120):
    for _ in range(16):
        state = rk4_step(state, dt / 16.0)
    frames[t] = composite_scene(bg_canvas, extracted_sprites, state)
artifact_io.save(frames, case_dir)`},{id:"gemini_wmle_p21",filter:"wmle",model:"Gemini Hydrogen",modelTone:"gemini",benchmark:"Last Exam · P21",title:"Cross-Model Comparison (Gemini Hydrogen)",prompt:"Same World Models’ Last Exam P21 hydrostatics scene synthesized by PixelWorld with Gemini Hydrogen.",video:"./media/wmle_demo.mp4",mode:"single",codeTitle:"generate.py — Gemini Hydrogen Hydrostatics Program",code:`# Synthesized directly in Python by Gemini Hydrogen
for t in range(120):
    levels = update_hydrostatic_state(levels, dt=1 / 24.0)
    frames[t] = composite_fluid_pixels(first_frame, vessel_roi, levels)
artifact_io.save(frames, case_dir)`},{id:"astra_pcve_heavy",filter:"pcve",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PCVE · Air Hockey",title:"Counterfactual Heavy Striker Edit",prompt:"Increase the striker mass in the source air-hockey chain video and recompute the downstream collision chain while preserving source textures.",video:"./media/astra_pcve_heavy_striker.mp4",mode:"single",codeTitle:"generate.py — Momentum-Conserving Collision Chain",code:`# Track source pucks across 96 frames & recompute post-impact velocities
v1_new, v2_new = elastic_1d_collision(m1_heavy, m2, v1_in, v2_in, e=restitution)
for t in range(96):
    positions = step_chain_collisions(positions, velocities, dt=1 / 24.0)
    frames[t] = composite_pucks_on_table(clean_table, puck_patches, positions)
artifact_io.save(frames, case_dir)`},{id:"astra_pcve_remove",filter:"pcve",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PCVE · Air Hockey",title:"Remove Middle Mallet Counterfactual",prompt:"Remove the middle mallet from the source video so the striker travels directly across the cleared gap.",video:"./media/astra_pcve_remove_mallet.mp4",mode:"single",codeTitle:"generate.py — Object Erasure & Trajectory Continuation",code:`# Erase middle mallet using temporal median of unoccluded table pixels
clean_table = temporal_median_background(source_frames, mallet_masks)
for t in range(96):
    pos = integrate_unobstructed_slide(x0, v0, mu_table, t / 24.0)
    frames[t] = composite_striker(clean_table, striker_patch, pos)
artifact_io.save(frames, case_dir)`},{id:"claude_pcve_0000",filter:"pcve",model:"Claude Opus 5.5",modelTone:"claude",benchmark:"PCVE · Case 0000",title:"Direct RGB vs. 3D Blender (Side-by-Side)",prompt:"Counterfactual rigid-body edit comparing PixelWorld (Direct RGB, preserving real pixels) against Controlled 3D Blender.",video:"./media/pcve_pw.mp4",compareVideo:"./media/pcve_blender.mp4",compareLabels:["PixelWorld (Claude Opus 5.5 · Direct RGB)","Controlled 3D Blender Baseline"],mode:"compare",codeTitle:"generate.py — Source-Pixel Reuse vs. 3D Reconstruction",code:`# Reuse exact photographed object & table pixels instead of 3D meshes
clean_bg = inpaint_moving_objects(source_frames, tracked_masks)
for t in range(96):
    xA, xB = integrate_edited_collision(t / 24.0, mass_ratio=4.0)
    frames[t] = composite_real_patches(clean_bg, (texA, xA), (texB, xB))
artifact_io.save(frames, case_dir)`},{id:"claude_pcve_0022",filter:"pcve",model:"Claude Opus 5.5",modelTone:"claude",benchmark:"PCVE · Case 0022",title:"Remove Football Obstruction (Side-by-Side)",prompt:"Remove the obstructing football so the pink ball rolls unimpeded (PixelWorld Direct RGB vs. Controlled 3D Blender).",video:"./media/pcve_pw2.mp4",compareVideo:"./media/pcve_blender2.mp4",compareLabels:["PixelWorld (Claude Opus 5.5 · Direct RGB)","Controlled 3D Blender Baseline"],mode:"compare",codeTitle:"generate.py — Obstruction Removal & Inertial Roll",code:`# Erase obstructing football & extrapolate pink ball past collision time
floor_bg = median_floor_without_football(source_frames, football_mask)
for t in range(96):
    pos = x0 + v0 * (t / 24.0)
    frames[t] = composite_ball(floor_bg, pink_ball_patch, pos)
artifact_io.save(frames, case_dir)`},{id:"astra_phygen_001",filter:"t2v",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PhyGenBench · T2V #1",title:"Zero-Reference Procedural Physics (T2V)",prompt:"Text-only video synthesis: construct scene geometry, lighting, shadows, and physical dynamics entirely from scratch in Python.",video:"./media/astra_phygen_001.mp4",mode:"single",codeTitle:"generate.py — From-Scratch Procedural Rendering",code:`# Build 3D-to-2D camera, lighting, and physical simulation purely in NumPy
camera = PerspectiveCamera(fov=42, pos=(0, -3.2, 1.4), look_at=(0, 0, 0.5))
for t in range(120):
    sim = step_physics(sim, dt=1 / 24.0)
    frames[t] = render_shaded_scene(H, W, camera, sim, light_dir)
artifact_io.save(frames, case_dir)`},{id:"astra_phygen_015",filter:"t2v",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PhyGenBench · T2V #15",title:"Text-to-Video Physical Dynamics (#15)",prompt:"Pure text-to-video synthesis by GPT-6.3-Astra on PhyGenBench, achieving 0.833 Closed score (tied #1 with Gemini Hydrogen).",video:"./media/astra_phygen_015.mp4",mode:"single",codeTitle:"generate.py — Analytic Lighting & Motion Synthesis",code:`# Construct procedural scene appearance and integrate governing equations
for t in range(120):
    state = integrate_dynamics(state, dt=1 / 24.0)
    frames[t] = draw_antialiased_frame(H, W, state)
artifact_io.save(frames, case_dir)`},{id:"astra_piq_0034",filter:"piq",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Physics-IQ · Case 0034",title:"Rainbow Block Dominoes Cascade",prompt:"Predict the 5-second domino toppling chain across the wooden tabletop directly from the photographed initial frame.",video:"./media/astra_piq_0034.mp4",mode:"single",fullCodeFile:"./code/astra_piq_0034.py",fullCodeLines:500,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (500 lines)"},{id:"astra_piq_0066",filter:"piq",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Physics-IQ · Case 0066",title:"Pouring Red Drink Into Glass Jar",prompt:"Simulate continuous liquid stream pouring from a dispenser tap into a transparent glass jar while preserving table and basket textures.",video:"./media/astra_piq_0066.mp4",mode:"single",fullCodeFile:"./code/astra_piq_0066.py",fullCodeLines:444,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (444 lines)"},{id:"astra_piq_0042",filter:"piq",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Physics-IQ · Case 0042",title:"Knife Slicing Fresh Orange on Board",prompt:"Model downward blade motion splitting the orange into two halves with consistent lighting and cutting-board background.",video:"./media/astra_piq_0042.mp4",mode:"single",fullCodeFile:"./code/astra_piq_0042.py",fullCodeLines:473,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (473 lines)"},{id:"astra_piq_0022",filter:"piq",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Physics-IQ · Case 0022",title:"Ball Rolling Off Table Edge (Free Fall)",prompt:"Track the rolling ball across the wood-grain table, detect the edge boundary, and transition smoothly into parabolic free fall.",video:"./media/astra_piq_0022.mp4",mode:"single",fullCodeFile:"./code/astra_piq_0022.py",fullCodeLines:308,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (308 lines)"},{id:"astra_pcve_0047",filter:"pcve",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PCVE · Curling",title:"Gentle Launch Curling Counterfactual",prompt:"Reduce the initial curling stone launch velocity so it stops short of colliding into the center house cluster.",video:"./media/astra_pcve_0047.mp4",mode:"single",fullCodeFile:"./code/astra_pcve_0047.py",fullCodeLines:174,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (174 lines)"},{id:"astra_pcve_0065",filter:"pcve",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PCVE · Dominoes",title:"Heavy Middle Domino Blocks Cascade",prompt:"Increase the mass of the middle domino block so it absorbs the impact and arrests the chain reaction.",video:"./media/astra_pcve_0065.mp4",mode:"single",fullCodeFile:"./code/astra_pcve_0065.py",fullCodeLines:220,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (220 lines)"},{id:"astra_pcve_0085",filter:"pcve",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PCVE · Billiards",title:"Heavy Cue Ball Pool Collision",prompt:"Increase cue-ball mass to alter post-collision momentum transfer across the green felt pool table.",video:"./media/astra_pcve_0085.mp4",mode:"single",fullCodeFile:"./code/astra_pcve_0085.py",fullCodeLines:194,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (194 lines)"},{id:"astra_pcve_0033",filter:"pcve",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PCVE · Bowling",title:"Lightweight Bowling Ball Impact",prompt:"Reduce bowling ball mass to alter pin scattering and deflection along the bowling alley lane.",video:"./media/astra_pcve_0033.mp4",mode:"single",fullCodeFile:"./code/astra_pcve_0033.py",fullCodeLines:354,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (354 lines)"},{id:"astra_pg_003",filter:"t2v",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PhyGenBench · Mechanics",title:"Zero-Gravity Orange Juice Pouring",prompt:"A bottle of juice is slowly poured out in the space station, releasing spherical floating droplets into microgravity.",video:"./media/astra_pg_003.mp4",mode:"single",fullCodeFile:"./code/astra_pg_003.py",fullCodeLines:540,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (540 lines)"},{id:"astra_pg_046",filter:"t2v",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PhyGenBench · Optics",title:"Green Laser Beam Through Milk Glass",prompt:"A concentrated green laser beam passes through a glass of milk, illustrating Tyndall scattering and volumetric glow.",video:"./media/astra_pg_046.mp4",mode:"single",fullCodeFile:"./code/astra_pg_046.py",fullCodeLines:402,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (402 lines)"},{id:"astra_pg_097",filter:"t2v",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PhyGenBench · Thermal",title:"Melting Wax Candle Timelapse",prompt:"A timelapse captures the gradual phase-change melting and pooling of a candle as the ambient temperature rises.",video:"./media/astra_pg_097.mp4",mode:"single",codeTitle:"generate.py — Thermal Phase-Change & Wax Pooling",code:`# Gradually lower candle height while expanding melted wax pool radius
for t in range(120):
    melt = smoothstep(t / 119.0)
    frames[t] = render_melting_candle(H, W, melt_ratio=melt)
artifact_io.save(frames, case_dir)`},{id:"astra_pg_127",filter:"t2v",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"PhyGenBench · Material",title:"Ignited Magnesium Strip White Flare",prompt:"A piece of magnesium held in metal tongs is ignited, emitting an intense blinding white flame and sparks.",video:"./media/astra_pg_127.mp4",mode:"single",fullCodeFile:"./code/astra_pg_127.py",fullCodeLines:481,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (481 lines)"},{id:"astra_rj_extra1",filter:"embodied",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"RoboJudge · Case 0001",title:"Robotic Arm Toasting Bread Slices",prompt:"In a fixed robotic workspace, a rigid embodied robotic arm proceeds to toast two slices of brown square bread.",video:"./media/astra_rj_extra1.mp4",mode:"single",fullCodeFile:"./code/astra_rj_extra1.py",fullCodeLines:487,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (487 lines)"},{id:"astra_rj_extra2",filter:"embodied",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"RoboJudge · Case 0003",title:"Embodied Household Item Sorting",prompt:"In a fixed robotic workspace, a rigid embodied robotic arm sorts laundry and personal care products cleanly.",video:"./media/astra_rj_extra2.mp4",mode:"single",fullCodeFile:"./code/astra_rj_extra2.py",fullCodeLines:489,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (489 lines)"},{id:"astra_rb_extra1",filter:"embodied",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"RBench · Case 0001",title:"Dual Grippers Tearing Paper Sheet",prompt:"The dual grippers cooperate to pull and tear off a sheet of toilet paper from the roll.",video:"./media/astra_rb_extra1.mp4",mode:"single",fullCodeFile:"./code/astra_rb_extra1.py",fullCodeLines:496,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (496 lines)"},{id:"astra_rb_extra2",filter:"embodied",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"RBench · Case 0002",title:"Bimanual Dough Cutting With Knife",prompt:"The dual robotic arms cooperate to steady and cut the strip-shaped dough in front of them using a knife.",video:"./media/astra_rb_extra2.mp4",mode:"single",fullCodeFile:"./code/astra_rb_extra2.py",fullCodeLines:460,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (460 lines)"},{id:"astra_wmle_extra1",filter:"wmle",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Last Exam · P10",title:"Linear Actuator Compression Dynamics",prompt:"Locked-off static camera: the linear actuator on the left slowly extends its ram to the right, pressing steadily against the pad.",video:"./media/astra_wmle_extra1.mp4",mode:"single",fullCodeFile:"./code/astra_wmle_extra1.py",fullCodeLines:307,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (307 lines)"},{id:"astra_wmle_extra2",filter:"wmle",model:"GPT-6.3-Astra",modelTone:"astra",benchmark:"Last Exam · P17",title:"Laser Refraction in Fresh Water Tank",prompt:"Static side view: preserve the transparent tank, clear fresh water, and laser source while computing Snell-law beam refraction.",video:"./media/astra_wmle_extra2.mp4",mode:"single",fullCodeFile:"./code/astra_wmle_extra2.py",fullCodeLines:126,codeTitle:"generate.py — Full Unabridged GPT-6.3-Astra Program (126 lines)"}],de=[{group:"Video generation baselines",name:"FLUX 3 Large",piq:51.11,wmle:null,phygen:null,pcve:null,reportedAll:!0},{group:"Video generation baselines",name:"Cosmos 3 Super",piq:42.68,wmle:42.46,phygen:null,pcve:"N/A",reportedAll:!0},{group:"Video generation baselines",name:"Seedance 2.5",piq:42.43,wmle:57.76,phygen:null,pcve:-.087,reportedAll:!0},{group:"Video generation baselines",name:"MiniMax H3",piq:39.79,wmle:54.89,phygen:.61,pcve:-.096,reportedAll:!0},{group:"Video generation baselines",name:"Wan 2.2-14B",piq:32.2,wmle:35.66,phygen:null,pcve:"N/A",reportedAll:!0},{group:"Video generation baselines",name:"Wan 2.2 TI2V-5B",piq:null,wmle:null,phygen:.54,pcve:"N/A",reportedAll:!0},{group:"Video generation baselines",name:"Wan 2.1-VACE",piq:null,wmle:null,phygen:null,pcve:-.042,reportedAll:!0},{group:"Hybrid baselines (prior work)",name:"Claude + Blender + Seedance 2.5",piq:null,wmle:65.52,wmleSuf:"<sup>†</sup>",phygen:null,pcve:"N/A",reportedAll:!0},{group:"Hybrid baselines (prior work)",name:"Coda-DaVinci + Seedance 2.5",piq:null,wmle:60.77,wmleSuf:"<sup>†</sup>",phygen:null,pcve:"N/A",reportedAll:!0},{group:"Hybrid baselines (prior work)",name:"VideoCoCo + Seedance 2.5",piq:null,wmle:59.37,wmleSuf:"<sup>†</sup>",phygen:null,pcve:"N/A",reportedAll:!0},{group:"Hybrid baselines (prior work)",name:"Video-Coder-9B + MiniMax H3",piq:null,wmle:null,phygen:.67,pcve:"N/A",reportedAll:!0},{group:"Hybrid baselines (prior work)",name:"VideoCoCo + OmniWeaving",piq:null,wmle:null,phygen:.56,pcve:"N/A",reportedAll:!0},{group:"Hybrid baselines (prior work)",name:"VideoPhysEdit + Wan-Move",piq:"N/A",wmle:"N/A",phygen:"N/A",pcve:.492,reportedAll:!0},{group:"Controlled baselines (ours)",name:"GPT-6.2-Sol + Blender",piq:42.36,piqSuf:"<sup>†</sup>",wmle:45.96,wmleSuf:"<sup>†</sup>",phygen:.769,pcve:.323},{group:"Controlled baselines (ours)",name:"GPT-6.2-Sol + Blender + MiniMax H3<sup>‡</sup>",piq:47.16,piqSuf:"<sup>†</sup>",wmle:51.52,wmleSuf:"<sup>†</sup>",phygen:.778,pcve:.098},{group:"PixelWorld (pixel programming)",name:"GPT-6.3-Astra",piq:60.46,wmle:73.54,phygen:.833,pcve:.788,ours:!0,best:!0},{group:"PixelWorld (pixel programming)",name:"Gemini Hydrogen",piq:54.93,wmle:62.47,phygen:.833,pcve:.746,ours:!0},{group:"PixelWorld (pixel programming)",name:"GPT-6.2-Astra",piq:54.04,wmle:69.57,phygen:.831,pcve:.745,ours:!0},{group:"PixelWorld (pixel programming)",name:"GPT-6.2-Sol",piq:52.71,wmle:69.52,phygen:.826,pcve:.729,ours:!0},{group:"PixelWorld (pixel programming)",name:"Claude Opus 5.5",piq:50.7,wmle:61.72,phygen:.826,pcve:.67,ours:!0},{group:"PixelWorld (pixel programming)",name:"GPT-6.1-Sol",piq:48.39,wmle:67.6,phygen:.823,pcve:.709,ours:!0},{group:"PixelWorld (pixel programming)",name:"Qwen4 Max",piq:45.88,wmle:72.13,phygen:.81,pcve:.616,ours:!0},{group:"PixelWorld (pixel programming)",name:"MiniMax M4",piq:44.96,wmle:60.71,phygen:.821,pcve:.628,ours:!0},{group:"PixelWorld (pixel programming)",name:"Kimi K3",piq:43.78,wmle:56.99,phygen:.784,pcve:.451,ours:!0},{group:"PixelWorld (pixel programming)",name:"GPT-5.6-Sol",piq:41.47,wmle:55.8,phygen:.803,pcve:.312,ours:!0},{group:"PixelWorld (pixel programming)",name:"DeepSeek-V4.1-Flash",piq:38.16,wmle:61.5,phygen:.719,pcve:.235,ours:!0},{group:"PixelWorld (pixel programming)",name:"Hunyuan HY4",piq:37.69,wmle:45.42,phygen:.78,pcve:.265,pcveSuf:"<sup>*</sup>",ours:!0},{group:"PixelWorld (pixel programming)",name:"GPT-5.6-Terra",piq:37.68,wmle:58.83,phygen:.781,pcve:.28,ours:!0},{group:"PixelWorld (pixel programming)",name:"GPT-5.6-Luna",piq:36.53,wmle:47.88,phygen:.733,pcve:.229,ours:!0}],ce=[{group:"Video generation baselines",name:"MiniMax H3",rbench:.325,robojudge:3.716,worldarena:69.68,reportedCols:["robojudge"]},{group:"Video generation baselines",name:"Cosmos 3 Super",rbench:.254,robojudge:3.497,worldarena:59.86,reportedCols:["robojudge"]},{group:"Video generation baselines",name:"Wan 2.2 TI2V-5B",rbench:.067,robojudge:2.584,worldarena:51.96,reportedCols:["robojudge"]},{group:"PixelWorld (pixel programming)",name:"GPT-6.3-Astra",rbench:.439,robojudge:4.11,worldarena:69.92,ours:!0,best:!0},{group:"PixelWorld (pixel programming)",name:"GPT-6.2-Sol",rbench:.283,robojudge:3.84,worldarena:67.06,ours:!0}],pe=[{group:"Image diffusion models",name:"Qwen-Image 2.1",omniphys:.212,phyedit:6.44},{group:"Image diffusion models",name:"MiniMax H3 Image",omniphys:.438,phyedit:7.6},{group:"PixelWorld (pixel programming)",name:"GPT-6.3-Astra",omniphys:.526,phyedit:8.25,ours:!0,best:!0},{group:"PixelWorld (pixel programming)",name:"GPT-6.2-Astra",omniphys:.511,phyedit:8.03,ours:!0},{group:"PixelWorld (pixel programming)",name:"Claude Opus 5.5",omniphys:.478,phyedit:7.73,ours:!0},{group:"PixelWorld (pixel programming)",name:"Gemini Hydrogen",omniphys:.474,phyedit:7.77,ours:!0},{group:"PixelWorld (pixel programming)",name:"GPT-6.1-Sol",omniphys:.471,phyedit:7.76,ours:!0},{group:"PixelWorld (pixel programming)",name:"GPT-6.2-Sol",omniphys:.464,phyedit:7.99,ours:!0},{group:"PixelWorld (pixel programming)",name:"DeepSeek-V4.1-Flash",omniphys:.394,phyedit:6.45,ours:!0}],me=[{model:"GPT-6.3-Astra",piqNo:58.41,piqYes:60.46,pcveNo:.815,pcveYes:.788},{model:"GPT-6.2-Sol",piqNo:47.21,piqYes:52.71,pcveNo:.716,pcveYes:.729},{model:"GPT-6.1-Sol",piqNo:44.2,piqYes:48.39,pcveNo:.646,pcveYes:.709},{model:"GPT-5.6-Sol",piqNo:37.85,piqYes:41.47,pcveNo:.308,pcveYes:.312},{model:"GPT-5.6-Terra",piqNo:34.4,piqYes:37.68,pcveNo:.234,pcveYes:.28},{model:"GPT-5.6-Luna",piqNo:33.81,piqYes:36.53,pcveNo:.161,pcveYes:.229},{model:"DeepSeek-V4.1-Flash",piqNo:34.18,piqYes:38.16,pcveNo:.182,pcveYes:.235}],ue=[{model:"GPT-6.3-Astra",family:"OpenAI",effort:"Medium",cost:.81,score:57.19,series:"astra63"},{model:"GPT-6.3-Astra",family:"OpenAI",effort:"High",cost:1.906,score:60.46,series:"astra63",isDefault:!0,label:"GPT-6.3-Astra (High)"},{model:"GPT-6.3-Astra",family:"OpenAI",effort:"Xhigh",cost:3.294,score:59.93,series:"astra63"},{model:"Claude Opus 5.5",family:"Anthropic",effort:"Low",cost:.717,score:48.57,series:"opus55"},{model:"Claude Opus 5.5",family:"Anthropic",effort:"High",cost:1.152,score:50.7,series:"opus55",isDefault:!0},{model:"Claude Opus 5.5",family:"Anthropic",effort:"Xhigh",cost:4.811,score:55.07,series:"opus55",label:"Opus 5.5 (Xhigh)"},{model:"GPT-6.2-Sol",family:"OpenAI",effort:"Medium",cost:.258,score:52.72,series:"sol62",label:"GPT-6.2-Sol (Med · $0.26)"},{model:"GPT-6.2-Sol",family:"OpenAI",effort:"High",cost:.533,score:52.71,series:"sol62",isDefault:!0},{model:"GPT-6.2-Sol",family:"OpenAI",effort:"Xhigh",cost:.765,score:53.25,series:"sol62"},{model:"GPT-6.1-Sol",family:"OpenAI",effort:"Medium",cost:.043,score:45.49,series:"sol61",label:"GPT-6.1-Sol (Med)"},{model:"GPT-6.1-Sol",family:"OpenAI",effort:"High",cost:1.26,score:48.39,series:"sol61",isDefault:!0},{model:"GPT-6.1-Sol",family:"OpenAI",effort:"Xhigh",cost:.526,score:50.22,series:"sol61"},{model:"GPT-5.6-Sol",family:"OpenAI",effort:"Medium",cost:.208,score:40.07,series:"sol56"},{model:"GPT-5.6-Sol",family:"OpenAI",effort:"High",cost:1.239,score:41.47,series:"sol56",isDefault:!0},{model:"GPT-5.6-Sol",family:"OpenAI",effort:"Xhigh",cost:1.352,score:41.62,series:"sol56"},{model:"GPT-5.6-Terra",family:"OpenAI",effort:"Medium",cost:.078,score:36.11,series:"terra56"},{model:"GPT-5.6-Terra",family:"OpenAI",effort:"High",cost:.172,score:37.68,series:"terra56",isDefault:!0},{model:"GPT-5.6-Terra",family:"OpenAI",effort:"Xhigh",cost:.564,score:39.14,series:"terra56"},{model:"GPT-5.6-Luna",family:"OpenAI",effort:"Medium",cost:.006,score:34.21,series:"luna56",label:"GPT-5.6-Luna ($0.006)"},{model:"GPT-5.6-Luna",family:"OpenAI",effort:"High",cost:.026,score:36.53,series:"luna56",isDefault:!0},{model:"GPT-5.6-Luna",family:"OpenAI",effort:"Xhigh",cost:.066,score:37.16,series:"luna56"},{model:"DeepSeek-V4.1-Flash",family:"DeepSeek",effort:"Low",cost:.084,score:35.02,series:"ds41"},{model:"DeepSeek-V4.1-Flash",family:"DeepSeek",effort:"High",cost:.105,score:38.16,series:"ds41",isDefault:!0},{model:"DeepSeek-V4.1-Flash",family:"DeepSeek",effort:"Higher",cost:.262,score:37.92,series:"ds41"},{model:"Gemini Hydrogen",family:"Google",effort:"High",cost:1.364,score:54.93,isDefault:!0,label:"Gemini Hydrogen"},{model:"GPT-6.2-Astra",family:"OpenAI",effort:"High",cost:.983,score:54.04,isDefault:!0},{model:"Qwen4 Max",family:"Alibaba",effort:"High",cost:.492,score:45.88,isDefault:!0},{model:"MiniMax M4",family:"MiniMax",effort:"High",cost:.892,score:44.96,isDefault:!0},{model:"Kimi K3",family:"Moonshot",effort:"High",cost:2.334,score:43.78,isDefault:!0},{model:"MiniMax H3 (Video API)",family:"VideoAPI",effort:"5s 768p",cost:.4,score:39.79,isApi:!0,label:"MiniMax H3 API ($0.40)"},{model:"Seedance 2.5 (Video API)",family:"VideoAPI",effort:"5s 720p",cost:1.156,score:42.43,isApi:!0,label:"Seedance 2.5 API ($1.16)"}],U=`@article{ma2026pixelworld,
  title   = {PixelWorld: Physically Consistent Video Generation with Pixel Programming},
  author  = {Ma, Siyuan and Peng, Ruotian and Wang, Yuntian and Wang, YuAn and Qi, Yu and Zhang, Wenqian and Liu, Feiyang and Ye, Cheng and Ye, Yixuan and Pang, Yatian and Wang, Siyuan and Liu, Zhen and Wen, Yandong and Liu, Weiyang},
  journal = {arXiv preprint},
  year    = {2026}
}`;function Q(l){return l.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;")}function ge(l){const o=Q(l);return o.trimStart().startsWith("#")?`<span class="cm">${o}</span>`:o.replace(/\b(def|class|for|in|range|if|elif|else|return|import|from|as|with|while|try|except|None|True|False)\b/g,'<span class="kw">$1</span>').replace(/\b(\d+(?:\.\d+)?)\b/g,'<span class="num">$1</span>')}function fe(l){return l.split(`
`).map((o,a)=>`<div class="code-line"><span class="code-ln">${a+1}</span><span class="code-txt">${ge(o)}</span></div>`).join("")}function h(l,o=2,a=!1){if(l==null)return'<span style="color:#969696">—</span>';const d=l.toFixed(o);return a?`<u class="reported" title="Reported from prior work or official leaderboard">${d}</u>`:d}function he(){let l=`
    <table class="method-table">
      <thead>
        <tr>
          <th>Method</th>
          <th>Physics-IQ ↑ (I2V)</th>
          <th>Last Exam ↑ (I2V)</th>
          <th>PhyGenBench ↑ (T2V)</th>
          <th>PCVE ↑ (V2V)</th>
        </tr>
      </thead>
      <tbody>
  `,o="";for(const a of de){a.group!==o&&(o=a.group,l+=`<tr class="group-row"><td colspan="5">${o}</td></tr>`);const d=!!a.reportedAll,s=(n,p,F,_="")=>{if(n==="N/A")return'<span style="color:#969696">N/A</span>';const x=h(n,p,d);return`${F?`<strong>${x}</strong>`:x}${_}`};l+=`
      <tr class="${a.best?"best-row":""}">
        <td>${a.name}</td>
        <td>${s(a.piq,2,a.piq===60.46,a.piqSuf||"")}</td>
        <td>${s(a.wmle,2,a.wmle===73.54,a.wmleSuf||"")}</td>
        <td>${s(a.phygen,3,a.phygen===.833,a.phygenSuf||"")}</td>
        <td>${s(a.pcve,3,a.pcve===.788,a.pcveSuf||"")}</td>
      </tr>
    `}return l+'</tbody></table><p class="table-note"><strong>Bold</strong> marks the best score; <u class="reported">underlined</u> scores are from prior evaluations. <sup>†</sup>Omits the frame-0 pixel-fidelity gate. <sup>‡</sup>Uses MiniMax H3 Turbo. <sup>*</sup>Includes failed submissions scored as 0.</p>'}function be(){let l=`
    <table class="method-table">
      <thead>
        <tr>
          <th>Method</th>
          <th>RBench<sup>†</sup> ↑</th>
          <th>RoboJudge ↑</th>
          <th>WorldArena2<sup>‡</sup> ↑</th>
        </tr>
      </thead>
      <tbody>
  `,o="";for(const a of ce){a.group!==o&&(o=a.group,l+=`<tr class="group-row"><td colspan="4">${o}</td></tr>`);const d=new Set(a.reportedCols||[]);l+=`
      <tr class="${a.best?"best-row":""}">
        <td>${a.name}</td>
        <td>${a.rbench===.439?`<strong>${h(a.rbench,3,d.has("rbench"))}</strong>`:h(a.rbench,3,d.has("rbench"))}</td>
        <td>${a.robojudge===4.11?`<strong>${h(a.robojudge,3,d.has("robojudge"))}</strong>`:h(a.robojudge,3,d.has("robojudge"))}</td>
        <td>${a.worldarena===69.92?`<strong>${h(a.worldarena,2,d.has("worldarena"))}</strong>`:h(a.worldarena,2,d.has("worldarena"))}</td>
      </tr>
    `}return l+'</tbody></table><p class="table-note"><strong>Bold</strong> marks the best score; <u class="reported">underlined</u> scores are from prior evaluations. <sup>†</sup>GPT-6.1-Sol judges RBench. <sup>‡</sup>Local 11-of-15 WorldArena2 average without unreleased ground-truth videos.</p>'}function ve(){let l=`
    <table class="method-table">
      <thead>
        <tr>
          <th>Method</th>
          <th>OmniPhys ↑ (T2I)</th>
          <th>PhyEditBench<sup>†</sup> ↑ (I2I)</th>
        </tr>
      </thead>
      <tbody>
  `,o="";for(const a of pe)a.group!==o&&(o=a.group,l+=`<tr class="group-row"><td colspan="3">${o}</td></tr>`),l+=`
      <tr class="${a.best?"best-row":""}">
        <td>${a.name}</td>
        <td>${a.omniphys===.526?`<strong>${h(a.omniphys,3)}</strong>`:h(a.omniphys,3)}</td>
        <td>${a.phyedit===8.25?`<strong>${h(a.phyedit,2)}</strong>`:h(a.phyedit,2)}</td>
      </tr>
    `;return l+'</tbody></table><p class="table-note"><strong>Bold</strong> marks the best score. <sup>†</sup>GPT-6.1-Sol judges PhyEditBench (238 TypeE edits).</p>'}function ye(){return`
    <table class="method-table">
      <thead>
        <tr>
          <th>Pipeline (Fixed LLM: GPT-6.2-Sol)</th>
          <th>Physics-IQ ↑</th>
          <th>Last Exam ↑</th>
          <th>PhyGenBench ↑</th>
          <th>PCVE ↑</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>GPT-6.2-Sol + Blender 4.5</td><td>42.36</td><td>45.96</td><td>0.769</td><td>0.323</td></tr>
        <tr><td>GPT-6.2-Sol + Blender + MiniMax H3 Turbo</td><td>47.16</td><td>51.52</td><td>0.778</td><td>0.098</td></tr>
        <tr class="best-row"><td>PixelWorld (pixel programming)</td><td>52.71</td><td>69.52</td><td>0.826</td><td>0.729</td></tr>
      </tbody>
    </table>
    <p class="table-note">All three controlled pipelines share the same GPT-6.2-Sol backbone, isolated workspace, and call budget.</p>
    <figure class="bordered">
      <img src="./media/fig3_pipeline.png" alt="Controlled rendering pipeline comparison" />
      <figcaption>Controlled pipeline comparison under fixed GPT-6.2-Sol. Pixel programming avoids both 3D scene construction distortion and downstream diffusion drift across all four video benchmarks.</figcaption>
    </figure>
  `}const B=new Map;function _e(){const l=document.querySelector("#app");l.innerHTML=`
    <header class="site-header">
      <div class="site-header-inner">
        <div class="navbar-logo">
          <a href="https://spherelab.ai" target="_blank" rel="noopener noreferrer" style="display:inline-flex;align-items:center;gap:8px;">
            <img src="./media/pixelworld-icon.svg" alt="" style="width:20px;height:20px;" />
            <span>SphereLab · PixelWorld</span>
          </a>
        </div>
        <nav class="header-links">
          <a href="#promo-video">Video</a>
          <a href="#demos">Demos &amp; Full Code</a>
          <a href="#method">Method</a>
          <a href="#results">Benchmarks</a>
          <a href="#ablations">Ablations</a>
          <a href="#citation">Citation</a>
        </nav>
      </div>
    </header>

    <main class="post-shell">
      <div class="post-heading">
        <div style="margin-bottom:10px;">
          <img src="./media/pixelworld-light.svg" alt="PixelWorld" style="height:44px;width:auto;display:block;" />
        </div>
        <h1 class="post-title">Physically Consistent Video Generation with Pixel Programming</h1>
        <div class="publish-metadata">
          <span class="authors-line">
            ${le.map(e=>e.bold?`<strong>${e.name}</strong><sup>${e.aff}</sup>`:`${e.name}<sup>${e.aff}</sup>`).join(", ")}.
          </span>
          <span class="aff-line">${ne.join(" &nbsp;·&nbsp; ")}</span>
          <span class="date-line">December 2026</span>
        </div>
        <div class="post-links">
          <a class="btn primary" href="#promo-video" id="watch-promo-btn">🎬 Watch Overview Video (1:24)</a>
          <a class="btn" href="#demos">▶ Interactive Demos &amp; Full Code</a>
          <a class="btn" href="./media/PixelWorld.pdf" target="_blank" rel="noopener noreferrer">📄 Paper (PDF)</a>
          <a class="btn" href="#citation">❝ BibTeX</a>
          <a class="btn" href="https://github.com/Sphere-AI-Lab/PixelWorld" target="_blank" rel="noopener noreferrer">
            <svg viewBox="0 0 16 16" fill="currentColor"><path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.012 8.012 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
            <span>GitHub</span>
          </a>
        </div>
      </div>

      <div class="post-content-shell">
        <nav class="left-toc" aria-label="Table of contents">
          <ul class="toc-list" id="toc-list">
            <li class="toc-item"><a href="#overview" class="is-active">Overview</a></li>
            <li class="toc-item"><a href="#demos">Interactive Demos</a></li>
            <li class="toc-item"><a href="#abstract">Abstract</a></li>
            <li class="toc-item"><a href="#method">Pixel Programming</a></li>
            <li class="toc-item"><a href="#results">Benchmark Results</a></li>
            <li class="toc-item"><a href="#ablations">Ablations &amp; Cost</a></li>
            <li class="toc-item"><a href="#citation">Citation</a></li>
          </ul>
        </nav>

        <article class="content">
          <section id="overview">
            <blockquote class="epigraph">
              <b>PixelWorld</b> is a simple, training-free framework for <em>pixel programming</em>: an LLM writes and executes Python code to compute scene dynamics and output raw RGB frames directly—without external physics engines, 3D renderers, or diffusion models.
            </blockquote>

            <div class="promo-showcase" id="promo-video">
              <div class="promo-video-wrap">
                <video
                  id="flagship-promo-player"
                  src="./media/pixelworld_promo_v2.mp4"
                  poster="./media/pixelworld_promo_v2_poster.jpg"
                  controls
                  playsinline
                  preload="metadata"
                ></video>
              </div>
            </div>

            <div class="hero-video-strip" id="hero-video-strip">
              <div class="hero-vtile" data-jump="astra_piq_0001">
                <video src="./media/astra_piq_01.mp4" autoplay loop muted playsinline></video>
                <div class="hero-vtile-cap"><strong>Physics-IQ · I2V</strong><span>GPT-6.3-Astra · Full Code (496L)</span></div>
              </div>
              <div class="hero-vtile" data-jump="astra_robojudge_0041">
                <video src="./media/astra_robojudge_0041.mp4" autoplay loop muted playsinline></video>
                <div class="hero-vtile-cap"><strong>RoboJudge · Embodied</strong><span>GPT-6.3-Astra · Full Code (388L)</span></div>
              </div>
              <div class="hero-vtile" data-jump="astra_pcve_heavy">
                <video src="./media/astra_pcve_heavy_striker.mp4" autoplay loop muted playsinline></video>
                <div class="hero-vtile-cap"><strong>PCVE · Video Editing</strong><span>GPT-6.3-Astra · 0.788 SOTA</span></div>
              </div>
              <div class="hero-vtile" data-jump="astra_phygen_001">
                <video src="./media/astra_phygen_001.mp4" autoplay loop muted playsinline></video>
                <div class="hero-vtile-cap"><strong>PhyGenBench · T2V</strong><span>GPT-6.3-Astra · 0.833 SOTA</span></div>
              </div>
            </div>

            <div class="pipeline-compare">
              <div class="pipe-card">
                <div class="pipe-kicker">1 · Video Diffusion</div>
                <div class="pipe-flow">
                  <span class="pipe-node">Prompt / Frame</span>
                  <span class="pipe-arrow">→</span>
                  <span class="pipe-node">Sample Noise</span>
                  <span class="pipe-arrow">→</span>
                  <span class="pipe-node">RGB</span>
                </div>
                <p class="pipe-note">Visually realistic, but struggles with quantitative physical consistency and counterfactual edits.</p>
              </div>
              <div class="pipe-card">
                <div class="pipe-kicker">2 · Hybrid (3D / Code + Diffusion)</div>
                <div class="pipe-flow">
                  <span class="pipe-node">LLM</span>
                  <span class="pipe-arrow">→</span>
                  <span class="pipe-node">3D Engine</span>
                  <span class="pipe-arrow">→</span>
                  <span class="pipe-node">Diffusion</span>
                </div>
                <p class="pipe-note">3D scene construction can distort geometry or materials, and downstream diffusion can alter prescribed motion.</p>
              </div>
              <div class="pipe-card ours">
                <div class="pipe-kicker">3 · PixelWorld (Pixel Programming)</div>
                <div class="pipe-flow">
                  <span class="pipe-node accent">LLM</span>
                  <span class="pipe-arrow">→</span>
                  <span class="pipe-node accent">Python Code</span>
                  <span class="pipe-arrow">→</span>
                  <span class="pipe-node accent">RGB Frames</span>
                </div>
                <p class="pipe-note">Unifies dynamics and RGB synthesis in a single executable program—reusing observed pixels directly, inspectable and training-free.</p>
              </div>
            </div>

            <div class="chart-card">
              <div class="chart-head">
                <div class="chart-title">Multi-Benchmark Physical Accuracy (Rescaled for Display)</div>
                <div class="chart-legend">
                  <span><i style="background:#1e6f50"></i>PixelWorld (GPT-6.3-Astra)</span>
                  <span><i style="background:#6488b4"></i>Best Hybrid</span>
                  <span><i style="background:#b8bec6"></i>Best Diffusion</span>
                </div>
              </div>
              ${[{name:"Physics-IQ",ours:60.46,hybrid:47.16,diff:51.11},{name:"Last Exam",ours:73.54,hybrid:65.52,diff:57.76},{name:"PhyGenBench",ours:83.3,hybrid:77.8,diff:61},{name:"PCVE Edit",ours:78.8,hybrid:49.2,diff:0,diffLabel:"−4.2"},{name:"RBench",ours:43.9,hybrid:null,diff:32.5},{name:"RoboJudge",ours:82.2,hybrid:null,diff:74.3},{name:"WorldArena2‡",ours:69.9,hybrid:null,diff:69.7},{name:"OmniPhys",ours:52.6,hybrid:null,diff:43.8},{name:"PhyEditBench",ours:82.5,hybrid:null,diff:76}].map(e=>`
                <div class="bar-row">
                  <div class="bar-bench">${e.name}</div>
                  <div class="bar-tracks">
                    <div class="bar-track"><div class="bar-fill ours" style="width:${e.ours}%"></div><span class="bar-val">${e.ours}</span></div>
                    ${e.hybrid!==null?`<div class="bar-track"><div class="bar-fill hybrid" style="width:${e.hybrid}%"></div><span class="bar-val">${e.hybrid}</span></div>`:""}
                    <div class="bar-track"><div class="bar-fill diff" style="width:${Math.max(1.5,e.diff)}%"></div><span class="bar-val">${e.diffLabel||e.diff}</span></div>
                  </div>
                </div>`).join("")}
            </div>

            <div class="contrib-grid">
              <div class="contrib">
                <div class="contrib-num">01 · Paradigm</div>
                <div class="contrib-title">Direct Pixel Programming</div>
                <p class="contrib-text">One training-free coding-agent interface unifies I2V, T2V, video editing, embodied rollouts, and image tasks directly in RGB space.</p>
              </div>
              <div class="contrib">
                <div class="contrib-num">02 · 9 / 9 Benchmarks</div>
                <div class="contrib-title">State-of-the-Art Physics</div>
                <p class="contrib-text">With GPT-6.3-Astra, PixelWorld outperforms all compared diffusion and hybrid baselines on primary metrics across all nine benchmarks.</p>
              </div>
              <div class="contrib">
                <div class="contrib-num">03 · Vision-Free Physics</div>
                <div class="contrib-title">58.41 Without Seeing</div>
                <p class="contrib-text">Even with visual input disabled to the LLM, GPT-6.3-Astra exceeds every evaluated video diffusion baseline by probing pixel arrays in code.</p>
              </div>
              <div class="contrib">
                <div class="contrib-num">04 · Efficiency</div>
                <div class="contrib-title">$0.258 per 5s 720p Clip</div>
                <p class="contrib-text">GPT-6.2-Sol at Medium beats Seedance 2.5 on Physics-IQ at roughly one fifth of its listed clip price and below MiniMax H3.</p>
              </div>
            </div>
          </section>

          <section id="demos">
            <h2>Interactive Demos &amp; Complete Generated Code</h2>
            <p>
              Browse real rollouts spanning multiple LLM backbones (<strong>GPT-6.3-Astra</strong>, <strong>Gemini Hydrogen</strong>, <strong>Claude Opus 5.5</strong>, <strong>GPT-6.2-Sol</strong>) across seven benchmarks. Every card shows its model and benchmark; click any card to inspect the video and Python code below. Cards marked <strong>Full Code</strong> load the complete, unabridged <code>generate.py</code> written by the LLM.
            </p>
            <div class="filter-bar" id="demo-filters">
              <button class="filter-btn active" data-filter="all">All</button>
              <button class="filter-btn" data-filter="embodied">Embodied</button>
              <button class="filter-btn" data-filter="piq">Physics-IQ</button>
              <button class="filter-btn" data-filter="wmle">Last Exam</button>
              <button class="filter-btn" data-filter="pcve">PCVE Edit</button>
              <button class="filter-btn" data-filter="t2v">PhyGenBench T2V</button>
            </div>
            <div class="demo-grid" id="demo-grid"></div>
            <div class="inspector-panel" id="demo-inspector"></div>
          </section>

          <section id="abstract">
            <h2>Abstract</h2>
            <p>
              Video generators produce visually realistic videos, yet still struggle with physical consistency. To better model physics, recent hybrid approaches decouple 3D simulation from diffusion rendering, but 3D scene construction can distort geometry or materials and downstream diffusion can still alter the prescribed motion. We observe that LLMs can write code not only to model a scene and its physical dynamics, but also to directly output the resulting RGB frames.
            </p>
            <p>
              Building on this observation, we introduce <strong>PixelWorld</strong>, a simple, training-free framework for <em>pixel programming</em>, in which an LLM writes and executes Python code to compute scene dynamics and output raw RGB frames directly, without external physics engines, 3D renderers, or diffusion models. Across 9 benchmarks covering physical video, embodied video, and image tasks, PixelWorld with GPT-6.3-Astra outperforms all compared diffusion and hybrid baselines on primary metrics. Evaluating 14 LLMs on the physical video tasks further shows that multiple LLM backbones broadly surpass existing video generators, while PixelWorld consistently outperforms both Blender and Blender-guided diffusion in controlled comparisons with GPT-6.2-Sol. Notably, PixelWorld can achieve lower generation costs than commercial video APIs, and with GPT-6.3-Astra still outperforms video diffusion baselines even without visual tokens. Our work establishes pixel programming as a simple, general paradigm for physical world modeling with LLMs directly in pixel space.
            </p>
          </section>

          <section id="method">
            <h2>Pixel Programming</h2>
            <p>
              Given a task specification <code>τ = (q, X, s)</code> consisting of a text prompt <code>q</code>, optional visual inputs <code>X</code>, and an output contract <code>s</code>, an LLM <code>M_θ</code> drives a coding agent <code>A_θ</code> inside an isolated offline Python workspace with standard numerical and image-processing libraries only.
            </p>
            <div class="algo-box">
              <div class="algo-title">Algorithm 1 &nbsp; Pixel programming in PixelWorld</div>
              <div class="algo-lines">
                <div><span class="ln">Input:</span> Task τ = (q, X, s), LLM M<sub>θ</sub>, max attempts K, token budget B</div>
                <div><span class="ln">Output:</span> Valid RGB output Y and program P, or failure</div>
                <div><span class="ln">1:</span> <strong>for</strong> k = 1, …, K <strong>do</strong></div>
                <div><span class="ln">2:</span> &nbsp;&nbsp;H ← {(q, X, s)}; &nbsp; P, Y ← ∅</div>
                <div><span class="ln">3:</span> &nbsp;&nbsp;<strong>while</strong> not finished and output tokens &lt; B <strong>do</strong></div>
                <div><span class="ln">4:</span> &nbsp;&nbsp;&nbsp;&nbsp;Sample action a ← M<sub>θ</sub>(H)</div>
                <div><span class="ln">5:</span> &nbsp;&nbsp;&nbsp;&nbsp;<strong>if</strong> a = EDIT <strong>then</strong> P ← Edit(P, a); &nbsp; Y ← ∅; &nbsp; H ← H ∪ {a}</div>
                <div><span class="ln">6:</span> &nbsp;&nbsp;&nbsp;&nbsp;<strong>else if</strong> a = EXEC <strong>then</strong> Y ← Exec(P; τ); &nbsp; H ← H ∪ {(a, console log)}</div>
                <div><span class="ln">7:</span> &nbsp;&nbsp;&nbsp;&nbsp;<strong>else if</strong> a = INSPECT <strong>then</strong> H ← H ∪ {(a, Inspect(a; X, Y))}</div>
                <div><span class="ln">8:</span> &nbsp;&nbsp;<strong>end while</strong></div>
                <div><span class="ln">9:</span> &nbsp;&nbsp;<strong>if</strong> Valid(Y; s) <strong>then return</strong> (Y, P)</div>
                <div><span class="ln">10:</span> <strong>end for</strong></div>
                <div><span class="ln">11:</span> <strong>return</strong> failure</div>
              </div>
            </div>

            <h3>Illustrative Walkthrough: How One Python Script Generates a Grasp Video</h3>
            <p>
              On RoboJudge (Case 0041), <strong>GPT-6.3-Astra</strong> writes a single 388-line Python program that decomposes the photographed workspace, plans a synchronized rigid-body trajectory, and renders every frame back-to-front without any neural video decoder.
            </p>
            <div class="fig2-walkthrough">
              <div class="fig2-top">
                <div class="fig2-prompt-box">
                  <div class="fig2-kicker">RoboJudge · Case 0041 · GPT-6.3-Astra</div>
                  <p class="fig2-prompt">“Place the pink dragon fruit onto the grey round plate using a rigid, physically consistent robotic grasp.”</p>
                  <div class="fig2-actions">
                    <button class="btn primary" data-jump="astra_robojudge_0041">Inspect Full 388-Line generate.py ↑</button>
                  </div>
                </div>
                <div class="fig2-live-box">
                  <video src="./media/astra_robojudge_0041.mp4" autoplay loop muted playsinline controls></video>
                  <div class="fig2-live-cap">Live rendered RGB output (120 frames · 24 FPS · pure Python/NumPy)</div>
                </div>
              </div>
              <div class="fig2-steps">
                <div class="fig2-step">
                  <img src="./media/fig2_step1.jpg" alt="Step 1: Initial Frame and Segmentation" />
                  <div class="fig2-step-body">
                    <div class="fig2-step-num">01 · t = 0.0 s · Segment &amp; Inpaint</div>
                    <p>Segments hands and dragon fruit from frame 0 and reconstructs exposed table pixels from nearby wood texture.</p>
                  </div>
                </div>
                <div class="fig2-step">
                  <img src="./media/fig2_step2.jpg" alt="Step 2: Contact and Lift" />
                  <div class="fig2-step-body">
                    <div class="fig2-step-num">02 · t = 1.5 s · Grip Contact &amp; Lift</div>
                    <p>Keeps the fruit stationary until fingers close, then couples fruit and grip points under one shared rigid transform.</p>
                  </div>
                </div>
                <div class="fig2-step">
                  <img src="./media/fig2_step3.jpg" alt="Step 3: Depth-Ordered Transport" />
                  <div class="fig2-step-body">
                    <div class="fig2-step-num">03 · t = 3.0 s · Occlusion Layering</div>
                    <p>Composites rear fingers → dragon fruit → front fingers back-to-front so occlusion stays consistent at every frame.</p>
                  </div>
                </div>
                <div class="fig2-step">
                  <img src="./media/fig2_step4.jpg" alt="Step 4: Placement on Plate" />
                  <div class="fig2-step-body">
                    <div class="fig2-step-num">04 · t = 4.6 s · Plate Placement</div>
                    <p>Lowers the fruit smoothly onto the plate center with soft contact shadows while preserving the static workspace pixel-for-pixel.</p>
                  </div>
                </div>
              </div>
            </div>
          </section>

          <section id="results">
            <h2>Benchmark Results</h2>
            <p>
              Across 14 multimodal LLMs and nine benchmarks, PixelWorld with <strong>GPT-6.3-Astra</strong> outperforms all compared video diffusion, image diffusion, and hybrid baselines on primary metrics.
            </p>
            <div class="filter-bar" id="result-tabs">
              <button class="filter-btn active" data-tab="video">Physical Video (4)</button>
              <button class="filter-btn" data-tab="embodied">Embodied Video (3)</button>
              <button class="filter-btn" data-tab="image">Physical Image (2)</button>
              <button class="filter-btn" data-tab="controlled">Controlled Blender</button>
            </div>
            <div class="table-scroll" id="result-container"></div>
          </section>

          <section id="ablations">
            <h2>Ablations &amp; Analysis</h2>
            <h3>1. Effect of Visual Access</h3>
            <p>
              Disabling visual input to the LLM (text-only feedback while Python still reads input pixel arrays), GPT-6.3-Astra scores <strong>58.41</strong> on Physics-IQ and <strong>0.815</strong> on PCVE, exceeding every evaluated video generation baseline.
            </p>
            <div class="table-scroll">
              <table class="method-table">
                <thead>
                  <tr><th>Model</th><th>Physics-IQ w/o Vis</th><th>Physics-IQ w/ Vis</th><th>PCVE w/o Vis</th><th>PCVE w/ Vis</th></tr>
                </thead>
                <tbody>
                  ${me.map((e,c)=>`<tr class="${c===0?"best-row":""}"><td>${e.model}</td><td>${e.piqNo>e.piqYes?`<strong>${e.piqNo.toFixed(2)}</strong>`:e.piqNo.toFixed(2)}</td><td>${e.piqYes>=e.piqNo?`<strong>${e.piqYes.toFixed(2)}</strong>`:e.piqYes.toFixed(2)}</td><td>${e.pcveNo>e.pcveYes?`<strong>${e.pcveNo.toFixed(3)}</strong>`:e.pcveNo.toFixed(3)}</td><td>${e.pcveYes>=e.pcveNo?`<strong>${e.pcveYes.toFixed(3)}</strong>`:e.pcveYes.toFixed(3)}</td></tr>`).join("")}
                </tbody>
              </table>
            </div>

            <h3>2. Reference Pixels &amp; Photographic Realism</h3>
            <p>
              When reference pixels are available (Physics-IQ and PCVE), direct pixel programming reuses real scene textures to approach MiniMax H3 in realism (4.77 vs. 4.95) while outperforming it in PSNR (35.03 vs. 21.26 dB on PCVE) and FVD (252.4 vs. 333.5 on Physics-IQ). On text-only PhyGenBench, synthesizing photorealistic appearance from scratch remains a key open frontier.
            </p>
            <figure class="bordered">
              <img src="./media/fig_appearance.png" alt="Visual quality pairs across Physics-IQ, PCVE, and PhyGenBench" />
              <figcaption>Matched visual-quality pairs across I2V (Physics-IQ), V2V (PCVE), and T2V (PhyGenBench).</figcaption>
            </figure>

            <h3>3. Test-Time Compute &amp; Cost Scaling</h3>
            <p>
              GPT-6.2-Sol at Medium effort scores <strong>52.72</strong> on Physics-IQ at <strong>$0.258</strong> per accepted 5-second 720p video—roughly one fifth of Seedance 2.5’s listed clip price and below MiniMax H3. Hover any point below to inspect exact cost, score, and reasoning effort.
            </p>
            <div class="cost-widget" id="cost-widget">
              <div class="cost-widget-head">
                <div>
                  <div class="cost-widget-title">Physics-IQ Verified Score vs. Accepted-Session API Cost (Log Scale)</div>
                  <div class="cost-widget-sub">198 clips at 720p / 24 FPS · Published Standard API rates · Hover points for details</div>
                </div>
                <div class="filter-bar" id="cost-filters" style="margin:0;">
                  <button class="filter-btn active" data-cost-mode="all">All Runs</button>
                  <button class="filter-btn" data-cost-mode="high">High Effort Only</button>
                  <button class="filter-btn" data-cost-mode="trajectories">Effort Trajectories</button>
                </div>
              </div>
              <div class="cost-svg-wrap" id="cost-svg-wrap">
                <div class="cost-tooltip" id="cost-tooltip"></div>
              </div>
              <div class="cost-legend">
                <span><i style="background:#164e87"></i>OpenAI</span>
                <span><i style="background:#0f766e"></i>Google</span>
                <span><i style="background:#b45309"></i>Anthropic</span>
                <span><i style="background:#6d28d9"></i>DeepSeek / Qwen / MiniMax / Kimi</span>
                <span><i class="diamond" style="background:#dc2626"></i>Commercial Video API</span>
              </div>
              <div class="cost-kpis">
                <div class="cost-kpi"><strong>$0.258 / clip</strong><span>GPT-6.2-Sol (Med) beats Seedance 2.5 at ~1/5 list price</span></div>
                <div class="cost-kpi"><strong>60.46 Verified</strong><span>GPT-6.3-Astra (High) at $1.906/clip (+9.35 over best video model)</span></div>
                <div class="cost-kpi"><strong>$0.006 / clip</strong><span>GPT-5.6-Luna (Med) scores 34.21, beating Wan 2.2-14B (32.20)</span></div>
              </div>
            </div>
          </section>

          <section id="citation">
            <h2>Citation</h2>
            <div class="bibtex-block">
              <button class="code-btn copy-btn" id="copy-bib">Copy</button>
              <pre style="margin:0;">${Q(U)}</pre>
            </div>
          </section>
        </article>
      </div>
    </main>

    <footer class="site-footer">
      SphereLab · PixelWorld
    </footer>
  `;const o=document.querySelector("#demo-grid"),a=document.querySelector("#demo-inspector"),d=document.querySelector("#demo-filters");let s="all",n=I[0].id,p=!1;async function F(e){const c=e.mode==="compare"?`
          <div class="compare-pair">
            <div>
              <div class="compare-label">${e.compareLabels[0]}</div>
              <video src="${e.video}" autoplay loop muted playsinline controls></video>
            </div>
            <div>
              <div class="compare-label">${e.compareLabels[1]}</div>
              <video src="${e.compareVideo}" autoplay loop muted playsinline controls></video>
            </div>
          </div>
        `:`<video src="${e.video}" autoplay loop muted playsinline controls></video>`;let i=e.code||"# Loading complete generate.py ...";if(e.fullCodeFile)if(B.has(e.fullCodeFile))i=B.get(e.fullCodeFile);else try{i=await(await fetch(e.fullCodeFile)).text(),B.set(e.fullCodeFile,i)}catch{i="# Unable to load full generate.py file."}const S=i.split(`
`).length;a.innerHTML=`
      <div class="inspector-head">
        <div>
          <span class="inspector-title">${e.title}</span>
          <div class="chip-row" style="margin-top:5px;">
            <span class="chip model-${e.modelTone}">Model: ${e.model}</span>
            <span class="chip bench">${e.benchmark}</span>
            ${e.fullCodeFile?`<span class="chip fullcode">Full generate.py (${S} lines)</span>`:""}
          </div>
        </div>
      </div>
      <div class="inspector-media">
        ${c}
        <p class="inspector-prompt"><strong>Prompt:</strong> ${e.prompt}</p>
      </div>
      <div class="code-toolbar">
        <span>${e.codeTitle}</span>
        <div class="code-toolbar-actions">
          ${e.fullCodeFile?`<button class="code-btn" id="toggle-expand">${p?"Collapse":"Expand Full Code"}</button>`:""}
          <button class="code-btn" id="copy-code">Copy Code</button>
          ${e.fullCodeFile?`<a class="code-btn" href="${e.fullCodeFile}" download="${e.id}_generate.py">Download .py</a>`:""}
        </div>
      </div>
      <div class="code-viewer ${p?"expanded":""}" id="code-viewer">
        ${fe(i)}
      </div>
    `;const T=a.querySelector("#toggle-expand");T&&T.addEventListener("click",()=>{p=!p,a.querySelector("#code-viewer").classList.toggle("expanded",p),T.textContent=p?"Collapse":"Expand Full Code"});const b=a.querySelector("#copy-code");b.addEventListener("click",async()=>{try{await navigator.clipboard.writeText(i),b.textContent="Copied!",setTimeout(()=>b.textContent="Copy Code",1600)}catch{b.textContent="Select & Copy"}})}function _(){const e=s==="all"?I:I.filter(i=>i.filter===s);!e.some(i=>i.id===n)&&e.length&&(n=e[0].id),d.querySelectorAll("button").forEach(i=>{i.classList.toggle("active",i.dataset.filter===s)}),o.innerHTML=e.map(i=>`
      <article class="demo-card ${i.id===n?"active":""}" data-id="${i.id}">
        <video autoplay loop muted playsinline preload="metadata"><source src="${i.video}" type="video/mp4"></video>
        <div class="demo-body">
          <div class="chip-row">
            <span class="chip model-${i.modelTone}">${i.model}</span>
            <span class="chip bench">${i.benchmark}</span>
            ${i.fullCodeFile?'<span class="chip fullcode">Full Code</span>':""}
          </div>
          <h4 class="demo-title">${i.title}</h4>
          <p class="demo-prompt">${i.prompt}</p>
        </div>
      </article>`).join(""),o.querySelectorAll(".demo-card").forEach(i=>{i.addEventListener("click",()=>{n=i.dataset.id,p=!1,_(),a.scrollIntoView({behavior:"smooth",block:"nearest"})})});const c=e.find(i=>i.id===n)||e[0];F(c)}d.querySelectorAll("button").forEach(e=>{e.addEventListener("click",()=>{s=e.dataset.filter,_()})}),document.querySelectorAll("[data-jump]").forEach(e=>{e.addEventListener("click",()=>{s="all",n=e.dataset.jump,p=!0,_(),a.scrollIntoView({behavior:"smooth",block:"start"})})}),_();const x=document.querySelector("#result-tabs"),A=document.querySelector("#result-container");function E(e){x.querySelectorAll("button").forEach(c=>c.classList.toggle("active",c.dataset.tab===e)),e==="video"&&(A.innerHTML=he()),e==="embodied"&&(A.innerHTML=be()),e==="image"&&(A.innerHTML=ve()),e==="controlled"&&(A.innerHTML=ye())}x.querySelectorAll("button").forEach(e=>e.addEventListener("click",()=>E(e.dataset.tab))),E("video");const V=[...document.querySelectorAll("#toc-list a")],H=V.map(e=>document.querySelector(e.getAttribute("href"))).filter(Boolean);window.addEventListener("scroll",()=>{var c;let e=(c=H[0])==null?void 0:c.id;for(const i of H)i.getBoundingClientRect().top<=120&&(e=i.id);V.forEach(i=>i.classList.toggle("is-active",i.getAttribute("href")==="#"+e))},{passive:!0});const k=document.querySelector("#cost-svg-wrap"),W=document.querySelector("#cost-filters");let G="all";const D={OpenAI:"#164e87",Google:"#0f766e",Anthropic:"#b45309",DeepSeek:"#6d28d9",Alibaba:"#7c3aed",MiniMax:"#8b5cf6",Moonshot:"#4f46e5",VideoAPI:"#dc2626"};function O(){const i={l:54,r:26,t:22,b:44},S=Math.log10(.0045),T=Math.log10(6.5),b=32,M=63,m=t=>i.l+(Math.log10(t)-S)/(T-S)*(760-i.l-i.r),u=t=>i.t+(M-t)/(M-b)*(370-i.t-i.b),w=ue.filter(t=>t.isApi?!0:G==="high"?t.isDefault:G==="trajectories"?!!t.series:!0),X=[...w].filter(t=>!t.isApi).sort((t,r)=>t.cost-r.cost),v=[];let j=-1/0;for(const t of X)t.score>j&&(j=t.score,v.push(t));const R=v.length>1?`M ${m(v[0].cost).toFixed(1)},${u(b).toFixed(1)} `+v.map(t=>`L ${m(t.cost).toFixed(1)},${u(t.score).toFixed(1)}`).join(" ")+` L ${m(6).toFixed(1)},${u(v[v.length-1].score).toFixed(1)} L ${m(6).toFixed(1)},${u(b).toFixed(1)} Z`:"",N=v.length>1?v.map((t,r)=>`${r===0?"M":"L"} ${m(t.cost).toFixed(1)},${u(t.score).toFixed(1)}`).join(" "):"",L=new Map;if(G!=="high")for(const t of w)t.series&&(L.has(t.series)||L.set(t.series,[]),L.get(t.series).push(t));const K=[.01,.03,.1,.3,1,3],z=[35,40,45,50,55,60],J=[...K.map(t=>{const r=m(t).toFixed(1),g=t<1?`$${t}`:`$${t.toFixed(0)}`;return`<line x1="${r}" y1="${i.t}" x2="${r}" y2="${370-i.b}" stroke="#e7e7e5" stroke-dasharray="3,3" />
                <text x="${r}" y="${370-i.b+16}" text-anchor="middle" font-size="11" fill="#6b7280">${g}</text>`}),...z.map(t=>{const r=u(t).toFixed(1);return`<line x1="${i.l}" y1="${r}" x2="${760-i.r}" y2="${r}" stroke="#e7e7e5" stroke-dasharray="3,3" />
                <text x="${i.l-9}" y="${Number(r)+4}" text-anchor="end" font-size="11" fill="#6b7280">${t}</text>`})].join(""),Z=[...L.values()].map(t=>{const r=t.map((f,P)=>`${P===0?"M":"L"} ${m(f.cost).toFixed(1)},${u(f.score).toFixed(1)}`).join(" "),g=D[t[0].family]||"#555";return`<path d="${r}" fill="none" stroke="${g}" stroke-width="1.5" stroke-opacity="0.38" />`}).join(""),y=w.filter(t=>t.isApi).sort((t,r)=>t.cost-r.cost),ee=y.length===2?`<path d="M ${m(y[0].cost).toFixed(1)},${u(b).toFixed(1)} L ${m(y[0].cost).toFixed(1)},${u(y[0].score).toFixed(1)} L ${m(y[1].cost).toFixed(1)},${u(y[1].score).toFixed(1)} L ${m(6).toFixed(1)},${u(y[1].score).toFixed(1)} L ${m(6).toFixed(1)},${u(b).toFixed(1)} Z" fill="rgba(220,38,38,0.06)" />`:"",te=w.map((t,r)=>{const g=m(t.cost),f=u(t.score),P=D[t.family]||"#333",q=t.isApi?6:t.effort==="Xhigh"||t.effort==="Higher"?6.5:t.effort==="High"?5.5:4.5,ae=t.isApi?`<rect x="${(g-5.2).toFixed(1)}" y="${(f-5.2).toFixed(1)}" width="10.4" height="10.4" transform="rotate(45 ${g.toFixed(1)} ${f.toFixed(1)})" fill="${P}" stroke="#fff" stroke-width="1.4" class="cost-pt" data-pidx="${r}" />`:`<circle cx="${g.toFixed(1)}" cy="${f.toFixed(1)}" r="${q}" fill="${P}" fill-opacity="0.9" stroke="#fff" stroke-width="1.3" class="cost-pt" data-pidx="${r}" />`;let Y="";if(t.label){const oe=t.cost>2.2?-9:t.isApi?9:8,se=t.cost>2.2?"end":"start",re=t.model.includes("6.2-Sol")?-9:t.model.includes("6.3-Astra")?-10:t.isApi?14:-8;Y=`<text x="${(g+oe).toFixed(1)}" y="${(f+re).toFixed(1)}" text-anchor="${se}" font-size="10.5" font-weight="600" fill="${t.isApi?"#b91c1c":"#1f2937"}" pointer-events="none">${t.label}</text>`}return ae+Y}).join(""),ie=`
      <svg viewBox="0 0 760 370" class="cost-svg" role="img" aria-label="Physics-IQ Score vs Cost Pareto Frontier">
        ${J}
        ${R?`<path d="${R}" fill="rgba(30,111,80,0.08)" />`:""}
        ${ee}
        ${N?`<path d="${N}" fill="none" stroke="#1e6f50" stroke-width="2" stroke-dasharray="5,4" />`:""}
        ${Z}
        <line x1="${i.l}" y1="${370-i.b}" x2="${760-i.r}" y2="${370-i.b}" stroke="#9ca3af" />
        <line x1="${i.l}" y1="${i.t}" x2="${i.l}" y2="${370-i.b}" stroke="#9ca3af" />
        <text x="${(i.l+760-i.r)/2}" y="362" text-anchor="middle" font-size="11.5" font-weight="600" fill="#374151">Accepted-Session API Cost per 5s 720p Video (USD, log scale)</text>
        <text x="16" y="${(i.t+370-i.b)/2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#374151" transform="rotate(-90 16 ${(i.t+370-i.b)/2})">Physics-IQ Verified ↑</text>
        ${te}
      </svg>
      <div class="cost-tooltip" id="cost-tooltip"></div>
    `;k.innerHTML=ie;const C=k.querySelector("#cost-tooltip");k.querySelectorAll(".cost-pt").forEach(t=>{const r=w[Number(t.dataset.pidx)];t.addEventListener("mouseenter",g=>{const f=k.getBoundingClientRect(),P=g.clientX-f.left,q=g.clientY-f.top;C.innerHTML=`
          <div class="ct-title">${r.model}</div>
          <div class="ct-meta">${r.isApi?"Commercial Video API":`${r.family} · ${r.effort} effort`}</div>
          <div class="ct-row"><span>Physics-IQ Verified</span><strong>${r.score.toFixed(2)}</strong></div>
          <div class="ct-row"><span>API Cost / Video</span><strong>$${r.cost.toFixed(3)}</strong></div>
        `,C.style.left=`${Math.min(f.width-195,Math.max(8,P+12))}px`,C.style.top=`${Math.max(8,q-78)}px`,C.classList.add("show")}),t.addEventListener("mouseleave",()=>C.classList.remove("show"))})}W.querySelectorAll("button").forEach(e=>{e.addEventListener("click",()=>{G=e.dataset.costMode,W.querySelectorAll("button").forEach(c=>c.classList.toggle("active",c===e)),O()})}),O();const $=document.querySelector("#copy-bib");$.addEventListener("click",async()=>{try{await navigator.clipboard.writeText(U),$.textContent="Copied!",setTimeout(()=>$.textContent="Copy",1600)}catch{$.textContent="Select & Copy"}})}_e();
