
build/exe/main_vec.exe:     file format elf32-littleriscv


Disassembly of section .text.init:

80000000 <_start>:
80000000:	71000137          	lui	sp,0x71000
80000004:	ff010113          	addi	sp,sp,-16 # 70fffff0 <_end+0xed6e10>
80000008:	f001d517          	auipc	a0,0xf001d
8000000c:	0b850513          	addi	a0,a0,184 # 7001d0c0 <image_buffer>
80000010:	f0021597          	auipc	a1,0xf0021
80000014:	0b058593          	addi	a1,a1,176 # 700210c0 <hilbert_out_buf>
80000018:	3a4000ef          	jal	ra,800003bc <hilbert_scan_vec>
8000001c:	f0021597          	auipc	a1,0xf0021
80000020:	0a458593          	addi	a1,a1,164 # 700210c0 <hilbert_out_buf>
80000024:	000012b7          	lui	t0,0x1

80000028 <dump_loop>:
80000028:	00028e63          	beq	t0,zero,80000044 <dump_done>
8000002c:	0005a007          	flw	ft0,0(a1)
80000030:	d0580337          	lui	t1,0xd0580
80000034:	00032027          	fsw	ft0,0(t1) # d0580000 <s4d_done+0x5057f428>
80000038:	00458593          	addi	a1,a1,4
8000003c:	fff28293          	addi	t0,t0,-1 # fff <OFF_LOG_A_REAL+0xeff>
80000040:	fe9ff06f          	jal	zero,80000028 <dump_loop>

80000044 <dump_done>:
80000044:	d0580337          	lui	t1,0xd0580
80000048:	00100293          	addi	t0,zero,1
8000004c:	00532023          	sw	t0,0(t1) # d0580000 <s4d_done+0x5057f428>

80000050 <actual_halt>:
80000050:	0000006f          	jal	zero,80000050 <actual_halt>

Disassembly of section .text:

80000054 <softmax_inplace_vec-0xc8>:
80000054:	ff010113          	addi	sp,sp,-16
80000058:	00112623          	sw	ra,12(sp)
8000005c:	00812423          	sw	s0,8(sp)
80000060:	00912223          	sw	s1,4(sp)
80000064:	01212023          	sw	s2,0(sp)
80000068:	00050413          	addi	s0,a0,0
8000006c:	00058493          	addi	s1,a1,0
80000070:	00000913          	addi	s2,zero,0
80000074:	00400293          	addi	t0,zero,4
80000078:	08595663          	bge	s2,t0,80000104 <actual_halt+0xb4>
8000007c:	f0015317          	auipc	t1,0xf0015
80000080:	a2430313          	addi	t1,t1,-1500 # 70014aa0 <fc_bias>
80000084:	00291393          	slli	t2,s2,0x2
80000088:	00730333          	add	t1,t1,t2
8000008c:	00032007          	flw	ft0,0(t1)
80000090:	f0014317          	auipc	t1,0xf0014
80000094:	61030313          	addi	t1,t1,1552 # 700146a0 <fc_weight>
80000098:	04000393          	addi	t2,zero,64
8000009c:	027903b3          	mul	t2,s2,t2
800000a0:	00239393          	slli	t2,t2,0x2
800000a4:	00730333          	add	t1,t1,t2
800000a8:	04000393          	addi	t2,zero,64
800000ac:	00040e13          	addi	t3,s0,0
800000b0:	00030e93          	addi	t4,t1,0
800000b4:	0d03ff57          	vsetvli	t5,t2,e32,m1,ta,ma
800000b8:	5e0031d7          	vmv.v.i	v3,0
800000bc:	02038663          	beq	t2,zero,800000e8 <actual_halt+0x98>
800000c0:	0d03ff57          	vsetvli	t5,t2,e32,m1,ta,ma
800000c4:	020e6007          	vle32.v	v0,(t3)
800000c8:	020ee087          	vle32.v	v1,(t4)
800000cc:	92009157          	vfmul.vv	v2,v0,v1
800000d0:	062191d7          	vfredusum.vs	v3,v2,v3
800000d4:	002f1f93          	slli	t6,t5,0x2
800000d8:	01fe0e33          	add	t3,t3,t6
800000dc:	01fe8eb3          	add	t4,t4,t6
800000e0:	41e383b3          	sub	t2,t2,t5
800000e4:	fd9ff06f          	jal	zero,800000bc <actual_halt+0x6c>
800000e8:	423010d7          	vfmv.f.s	ft1,v3
800000ec:	00107053          	fadd.s	ft0,ft0,ft1
800000f0:	00291293          	slli	t0,s2,0x2
800000f4:	005482b3          	add	t0,s1,t0
800000f8:	0002a027          	fsw	ft0,0(t0)
800000fc:	00190913          	addi	s2,s2,1
80000100:	f75ff06f          	jal	zero,80000074 <actual_halt+0x24>
80000104:	00012903          	lw	s2,0(sp)
80000108:	00412483          	lw	s1,4(sp)
8000010c:	00812403          	lw	s0,8(sp)
80000110:	00c12083          	lw	ra,12(sp)
80000114:	01010113          	addi	sp,sp,16
80000118:	00008067          	jalr	zero,0(ra)

8000011c <softmax_inplace_vec>:
8000011c:	ff010113          	addi	sp,sp,-16
80000120:	00112623          	sw	ra,12(sp)
80000124:	00050293          	addi	t0,a0,0
80000128:	00400313          	addi	t1,zero,4
8000012c:	0002a007          	flw	ft0,0(t0)
80000130:	0042a087          	flw	ft1,4(t0)
80000134:	0082a107          	flw	ft2,8(t0)
80000138:	00c2a187          	flw	ft3,12(t0)
8000013c:	28101053          	fmax.s	ft0,ft0,ft1
80000140:	28201053          	fmax.s	ft0,ft0,ft2
80000144:	28301053          	fmax.s	ft0,ft0,ft3
80000148:	20000253          	fsgnj.s	ft4,ft0,ft0
8000014c:	0002a087          	flw	ft1,0(t0)
80000150:	0840f0d3          	fsub.s	ft1,ft1,ft4
80000154:	2c4000ef          	jal	ra,80000418 <expf>
80000158:	00a2a027          	fsw	fa0,0(t0)
8000015c:	20a502d3          	fsgnj.s	ft5,fa0,fa0
80000160:	0042a087          	flw	ft1,4(t0)
80000164:	0840f553          	fsub.s	fa0,ft1,ft4
80000168:	2b0000ef          	jal	ra,80000418 <expf>
8000016c:	00a2a227          	fsw	fa0,4(t0)
80000170:	00a2f2d3          	fadd.s	ft5,ft5,fa0
80000174:	0082a087          	flw	ft1,8(t0)
80000178:	0840f553          	fsub.s	fa0,ft1,ft4
8000017c:	29c000ef          	jal	ra,80000418 <expf>
80000180:	00a2a427          	fsw	fa0,8(t0)
80000184:	00a2f2d3          	fadd.s	ft5,ft5,fa0
80000188:	00c2a087          	flw	ft1,12(t0)
8000018c:	0840f553          	fsub.s	fa0,ft1,ft4
80000190:	288000ef          	jal	ra,80000418 <expf>
80000194:	00a2a627          	fsw	fa0,12(t0)
80000198:	00a2f2d3          	fadd.s	ft5,ft5,fa0
8000019c:	0002a087          	flw	ft1,0(t0)
800001a0:	1850f0d3          	fdiv.s	ft1,ft1,ft5
800001a4:	0012a027          	fsw	ft1,0(t0)
800001a8:	0042a087          	flw	ft1,4(t0)
800001ac:	1850f0d3          	fdiv.s	ft1,ft1,ft5
800001b0:	0012a227          	fsw	ft1,4(t0)
800001b4:	0082a087          	flw	ft1,8(t0)
800001b8:	1850f0d3          	fdiv.s	ft1,ft1,ft5
800001bc:	0012a427          	fsw	ft1,8(t0)
800001c0:	00c2a087          	flw	ft1,12(t0)
800001c4:	1850f0d3          	fdiv.s	ft1,ft1,ft5
800001c8:	0012a627          	fsw	ft1,12(t0)
800001cc:	00c12083          	lw	ra,12(sp)
800001d0:	01010113          	addi	sp,sp,16
800001d4:	00008067          	jalr	zero,0(ra)

800001d8 <test_fc_softmax_vec>:
800001d8:	ff010113          	addi	sp,sp,-16
800001dc:	00112623          	sw	ra,12(sp)
800001e0:	f0025597          	auipc	a1,0xf0025
800001e4:	ee058593          	addi	a1,a1,-288 # 700250c0 <logits_buf>
800001e8:	110000ef          	jal	ra,800002f8 <fc_layer_vec>
800001ec:	f0025297          	auipc	t0,0xf0025
800001f0:	ed428293          	addi	t0,t0,-300 # 700250c0 <logits_buf>
800001f4:	f0025317          	auipc	t1,0xf0025
800001f8:	edc30313          	addi	t1,t1,-292 # 700250d0 <probs_buf>
800001fc:	0002a383          	lw	t2,0(t0)
80000200:	00732023          	sw	t2,0(t1)
80000204:	0042a383          	lw	t2,4(t0)
80000208:	00732223          	sw	t2,4(t1)
8000020c:	0082a383          	lw	t2,8(t0)
80000210:	00732423          	sw	t2,8(t1)
80000214:	00c2a383          	lw	t2,12(t0)
80000218:	00732623          	sw	t2,12(t1)
8000021c:	f0025517          	auipc	a0,0xf0025
80000220:	eb450513          	addi	a0,a0,-332 # 700250d0 <probs_buf>
80000224:	00400593          	addi	a1,zero,4
80000228:	ef5ff0ef          	jal	ra,8000011c <softmax_inplace_vec>
8000022c:	00c12083          	lw	ra,12(sp)
80000230:	01010113          	addi	sp,sp,16
80000234:	00008067          	jalr	zero,0(ra)

80000238 <uproject_vec>:
80000238:	fe010113          	addi	sp,sp,-32
8000023c:	00112e23          	sw	ra,28(sp)
80000240:	00812c23          	sw	s0,24(sp)
80000244:	00912a23          	sw	s1,20(sp)
80000248:	01212823          	sw	s2,16(sp)
8000024c:	01312623          	sw	s3,12(sp)
80000250:	01412423          	sw	s4,8(sp)
80000254:	00050413          	addi	s0,a0,0
80000258:	00058493          	addi	s1,a1,0
8000025c:	f0019917          	auipc	s2,0xf0019
80000260:	85490913          	addi	s2,s2,-1964 # 70018ab0 <uproject_w>
80000264:	f0019997          	auipc	s3,0xf0019
80000268:	94c98993          	addi	s3,s3,-1716 # 70018bb0 <uproject_b>
8000026c:	00000293          	addi	t0,zero,0
80000270:	00001337          	lui	t1,0x1

80000274 <uproject_loop>:
80000274:	0662d263          	bge	t0,t1,800002d8 <uproject_done>
80000278:	00229393          	slli	t2,t0,0x2
8000027c:	007403b3          	add	t2,s0,t2
80000280:	0003a007          	flw	ft0,0(t2)
80000284:	04000e13          	addi	t3,zero,64
80000288:	03c28eb3          	mul	t4,t0,t3
8000028c:	002e9e93          	slli	t4,t4,0x2
80000290:	01d48eb3          	add	t4,s1,t4
80000294:	04000f13          	addi	t5,zero,64
80000298:	00090f93          	addi	t6,s2,0
8000029c:	00098a13          	addi	s4,s3,0

800002a0 <uproject_inner>:
800002a0:	020f0863          	beq	t5,zero,800002d0 <uproject_loop_inc>
800002a4:	0d0f7657          	vsetvli	a2,t5,e32,m1,ta,ma
800002a8:	020a6007          	vle32.v	v0,(s4)
800002ac:	020fe087          	vle32.v	v1,(t6)
800002b0:	b2105057          	vfmacc.vf	v0,ft0,v1
800002b4:	020ee027          	vse32.v	v0,(t4)
800002b8:	00261693          	slli	a3,a2,0x2
800002bc:	00df8fb3          	add	t6,t6,a3
800002c0:	00da0a33          	add	s4,s4,a3
800002c4:	00de8eb3          	add	t4,t4,a3
800002c8:	40cf0f33          	sub	t5,t5,a2
800002cc:	fd5ff06f          	jal	zero,800002a0 <uproject_inner>

800002d0 <uproject_loop_inc>:
800002d0:	00128293          	addi	t0,t0,1
800002d4:	fa1ff06f          	jal	zero,80000274 <uproject_loop>

800002d8 <uproject_done>:
800002d8:	00812a03          	lw	s4,8(sp)
800002dc:	00c12983          	lw	s3,12(sp)
800002e0:	01012903          	lw	s2,16(sp)
800002e4:	01412483          	lw	s1,20(sp)
800002e8:	01812403          	lw	s0,24(sp)
800002ec:	01c12083          	lw	ra,28(sp)
800002f0:	02010113          	addi	sp,sp,32
800002f4:	00008067          	jalr	zero,0(ra)

800002f8 <fc_layer_vec>:
800002f8:	ff010113          	addi	sp,sp,-16
800002fc:	00112623          	sw	ra,12(sp)
80000300:	00812423          	sw	s0,8(sp)
80000304:	00912223          	sw	s1,4(sp)
80000308:	00050413          	addi	s0,a0,0
8000030c:	00058493          	addi	s1,a1,0
80000310:	f0019297          	auipc	t0,0xf0019
80000314:	9a028293          	addi	t0,t0,-1632 # 70018cb0 <fc_weights>
80000318:	f0019317          	auipc	t1,0xf0019
8000031c:	d9830313          	addi	t1,t1,-616 # 700190b0 <fc_bias>
80000320:	00000393          	addi	t2,zero,0

80000324 <fc_outer_loop>:
80000324:	00400e13          	addi	t3,zero,4
80000328:	09c3d063          	bge	t2,t3,800003a8 <fc_done>
8000032c:	04000e13          	addi	t3,zero,64
80000330:	00040e93          	addi	t4,s0,0
80000334:	00028f13          	addi	t5,t0,0
80000338:	0d0e7657          	vsetvli	a2,t3,e32,m1,ta,ma
8000033c:	2e210157          	vxor.vv	v2,v2,v2

80000340 <fc_inner_loop>:
80000340:	020e0463          	beq	t3,zero,80000368 <fc_dot_done>
80000344:	0d0e7657          	vsetvli	a2,t3,e32,m1,ta,ma
80000348:	020ee007          	vle32.v	v0,(t4)
8000034c:	020f6087          	vle32.v	v1,(t5)
80000350:	b2101157          	vfmacc.vv	v2,v0,v1
80000354:	00261693          	slli	a3,a2,0x2
80000358:	00de8eb3          	add	t4,t4,a3
8000035c:	00df0f33          	add	t5,t5,a3
80000360:	40ce0e33          	sub	t3,t3,a2
80000364:	fddff06f          	jal	zero,80000340 <fc_inner_loop>

80000368 <fc_dot_done>:
80000368:	0d0e7657          	vsetvli	a2,t3,e32,m1,ta,ma
8000036c:	4200d1d7          	vfmv.s.f	v3,ft1
80000370:	f00000d3          	fmv.w.x	ft1,zero
80000374:	4200d1d7          	vfmv.s.f	v3,ft1
80000378:	062191d7          	vfredusum.vs	v3,v2,v3
8000037c:	42301057          	vfmv.f.s	ft0,v3
80000380:	00239693          	slli	a3,t2,0x2
80000384:	00d30733          	add	a4,t1,a3
80000388:	00072087          	flw	ft1,0(a4)
8000038c:	00107053          	fadd.s	ft0,ft0,ft1
80000390:	00239693          	slli	a3,t2,0x2
80000394:	00d48733          	add	a4,s1,a3
80000398:	00072027          	fsw	ft0,0(a4)
8000039c:	10028293          	addi	t0,t0,256
800003a0:	00138393          	addi	t2,t2,1
800003a4:	f81ff06f          	jal	zero,80000324 <fc_outer_loop>

800003a8 <fc_done>:
800003a8:	00412483          	lw	s1,4(sp)
800003ac:	00812403          	lw	s0,8(sp)
800003b0:	00c12083          	lw	ra,12(sp)
800003b4:	01010113          	addi	sp,sp,16
800003b8:	00008067          	jalr	zero,0(ra)

800003bc <hilbert_scan_vec>:
800003bc:	ff010113          	addi	sp,sp,-16
800003c0:	00112623          	sw	ra,12(sp)
800003c4:	00812423          	sw	s0,8(sp)
800003c8:	00912223          	sw	s1,4(sp)
800003cc:	00050413          	addi	s0,a0,0
800003d0:	00058493          	addi	s1,a1,0
800003d4:	f0019297          	auipc	t0,0xf0019
800003d8:	cec28293          	addi	t0,t0,-788 # 700190c0 <hilbert_idx>
800003dc:	00001337          	lui	t1,0x1

800003e0 <hilbert_loop>:
800003e0:	010373d7          	vsetvli	t2,t1,e32,m1,tu,mu
800003e4:	0202e007          	vle32.v	v0,(t0)
800003e8:	0e046107          	vloxei32.v	v2,(s0),v0
800003ec:	0204e127          	vse32.v	v2,(s1)
800003f0:	00239e13          	slli	t3,t2,0x2
800003f4:	01c282b3          	add	t0,t0,t3
800003f8:	01c484b3          	add	s1,s1,t3
800003fc:	40730333          	sub	t1,t1,t2
80000400:	fe6040e3          	blt	zero,t1,800003e0 <hilbert_loop>

80000404 <hilbert_done>:
80000404:	00412483          	lw	s1,4(sp)
80000408:	00812403          	lw	s0,8(sp)
8000040c:	00c12083          	lw	ra,12(sp)
80000410:	01010113          	addi	sp,sp,16
80000414:	00008067          	jalr	zero,0(ra)

80000418 <expf>:
80000418:	70000537          	lui	a0,0x70000
8000041c:	00050513          	addi	a0,a0,0 # 70000000 <expf_consts>
80000420:	00052087          	flw	ft1,0(a0)
80000424:	00452107          	flw	ft2,4(a0)
80000428:	a0a092d3          	flt.s	t0,ft1,fa0
8000042c:	08029463          	bne	t0,zero,800004b4 <expf_overflow>
80000430:	a02512d3          	flt.s	t0,fa0,ft2
80000434:	08029463          	bne	t0,zero,800004bc <expf_underflow>
80000438:	00852187          	flw	ft3,8(a0)
8000043c:	00c52207          	flw	ft4,12(a0)
80000440:	01052287          	flw	ft5,16(a0)
80000444:	01452087          	flw	ft1,20(a0)
80000448:	10357053          	fmul.s	ft0,fa0,ft3
8000044c:	00107053          	fadd.s	ft0,ft0,ft1
80000450:	c0002353          	fcvt.w.s	t1,ft0,rdn
80000454:	d0037053          	fcvt.s.w	ft0,t1
80000458:	104070d3          	fmul.s	ft1,ft0,ft4
8000045c:	10507153          	fmul.s	ft2,ft0,ft5
80000460:	081570d3          	fsub.s	ft1,fa0,ft1
80000464:	0820f0d3          	fsub.s	ft1,ft1,ft2
80000468:	01852107          	flw	ft2,24(a0)
8000046c:	01c52187          	flw	ft3,28(a0)
80000470:	02052207          	flw	ft4,32(a0)
80000474:	02452287          	flw	ft5,36(a0)
80000478:	18117143          	fmadd.s	ft2,ft2,ft1,ft3
8000047c:	02852187          	flw	ft3,40(a0)
80000480:	20117143          	fmadd.s	ft2,ft2,ft1,ft4
80000484:	02c52207          	flw	ft4,44(a0)
80000488:	28117143          	fmadd.s	ft2,ft2,ft1,ft5
8000048c:	18117143          	fmadd.s	ft2,ft2,ft1,ft3
80000490:	20117143          	fmadd.s	ft2,ft2,ft1,ft4
80000494:	08117143          	fmadd.s	ft2,ft2,ft1,ft1
80000498:	03052187          	flw	ft3,48(a0)
8000049c:	00317153          	fadd.s	ft2,ft2,ft3
800004a0:	07f30313          	addi	t1,t1,127 # 107f <OFF_LOG_A_REAL+0xf7f>
800004a4:	01731313          	slli	t1,t1,0x17
800004a8:	f00301d3          	fmv.w.x	ft3,t1
800004ac:	10317553          	fmul.s	fa0,ft2,ft3
800004b0:	00008067          	jalr	zero,0(ra)

800004b4 <expf_overflow>:
800004b4:	03452507          	flw	fa0,52(a0)
800004b8:	00008067          	jalr	zero,0(ra)

800004bc <expf_underflow>:
800004bc:	f0000553          	fmv.w.x	fa0,zero
800004c0:	00008067          	jalr	zero,0(ra)

800004c4 <sinf>:
800004c4:	700003b7          	lui	t2,0x70000
800004c8:	03838393          	addi	t2,t2,56 # 70000038 <trig_consts>
800004cc:	0003ae07          	flw	ft8,0(t2)
800004d0:	0043ae87          	flw	ft9,4(t2)
800004d4:	0083a387          	flw	ft7,8(t2)
800004d8:	11c57053          	fmul.s	ft0,fa0,ft8
800004dc:	00707053          	fadd.s	ft0,ft0,ft7
800004e0:	c00022d3          	fcvt.w.s	t0,ft0,rdn
800004e4:	d002f053          	fcvt.s.w	ft0,t0
800004e8:	11d070d3          	fmul.s	ft1,ft0,ft9
800004ec:	08157353          	fsub.s	ft6,fa0,ft1
800004f0:	0032f313          	andi	t1,t0,3
800004f4:	00100293          	addi	t0,zero,1
800004f8:	04530263          	beq	t1,t0,8000053c <sinf_q1>
800004fc:	00200293          	addi	t0,zero,2
80000500:	06530a63          	beq	t1,t0,80000574 <sinf_q2>
80000504:	00300293          	addi	t0,zero,3
80000508:	0a530063          	beq	t1,t0,800005a8 <sinf_q3>

8000050c <sinf_sin>:
8000050c:	700002b7          	lui	t0,0x70000
80000510:	04428293          	addi	t0,t0,68 # 70000044 <sin_coeffs>
80000514:	0002a007          	flw	ft0,0(t0)
80000518:	0042a087          	flw	ft1,4(t0)
8000051c:	0082a107          	flw	ft2,8(t0)
80000520:	00c2a187          	flw	ft3,12(t0)
80000524:	10637253          	fmul.s	ft4,ft6,ft6
80000528:	0802704b          	fnmsub.s	ft0,ft4,ft0,ft1
8000052c:	1002704b          	fnmsub.s	ft0,ft4,ft0,ft2
80000530:	1802704b          	fnmsub.s	ft0,ft4,ft0,ft3
80000534:	10037553          	fmul.s	fa0,ft6,ft0
80000538:	00008067          	jalr	zero,0(ra)

8000053c <sinf_q1>:
8000053c:	700002b7          	lui	t0,0x70000
80000540:	05428293          	addi	t0,t0,84 # 70000054 <cos_coeffs>
80000544:	0002a007          	flw	ft0,0(t0)
80000548:	0042a087          	flw	ft1,4(t0)
8000054c:	0082a107          	flw	ft2,8(t0)
80000550:	00c2a187          	flw	ft3,12(t0)
80000554:	0102a287          	flw	ft5,16(t0)
80000558:	10637253          	fmul.s	ft4,ft6,ft6
8000055c:	0802704b          	fnmsub.s	ft0,ft4,ft0,ft1
80000560:	1002704b          	fnmsub.s	ft0,ft4,ft0,ft2
80000564:	1802704b          	fnmsub.s	ft0,ft4,ft0,ft3
80000568:	2802704b          	fnmsub.s	ft0,ft4,ft0,ft5
8000056c:	20000553          	fsgnj.s	fa0,ft0,ft0
80000570:	00008067          	jalr	zero,0(ra)

80000574 <sinf_q2>:
80000574:	700002b7          	lui	t0,0x70000
80000578:	04428293          	addi	t0,t0,68 # 70000044 <sin_coeffs>
8000057c:	0002a007          	flw	ft0,0(t0)
80000580:	0042a087          	flw	ft1,4(t0)
80000584:	0082a107          	flw	ft2,8(t0)
80000588:	00c2a187          	flw	ft3,12(t0)
8000058c:	10637253          	fmul.s	ft4,ft6,ft6
80000590:	0802704b          	fnmsub.s	ft0,ft4,ft0,ft1
80000594:	1002704b          	fnmsub.s	ft0,ft4,ft0,ft2
80000598:	1802704b          	fnmsub.s	ft0,ft4,ft0,ft3
8000059c:	10037553          	fmul.s	fa0,ft6,ft0
800005a0:	20a51553          	fsgnjn.s	fa0,fa0,fa0
800005a4:	00008067          	jalr	zero,0(ra)

800005a8 <sinf_q3>:
800005a8:	700002b7          	lui	t0,0x70000
800005ac:	05428293          	addi	t0,t0,84 # 70000054 <cos_coeffs>
800005b0:	0002a007          	flw	ft0,0(t0)
800005b4:	0042a087          	flw	ft1,4(t0)
800005b8:	0082a107          	flw	ft2,8(t0)
800005bc:	00c2a187          	flw	ft3,12(t0)
800005c0:	0102a287          	flw	ft5,16(t0)
800005c4:	10637253          	fmul.s	ft4,ft6,ft6
800005c8:	0802704b          	fnmsub.s	ft0,ft4,ft0,ft1
800005cc:	1002704b          	fnmsub.s	ft0,ft4,ft0,ft2
800005d0:	1802704b          	fnmsub.s	ft0,ft4,ft0,ft3
800005d4:	2802704b          	fnmsub.s	ft0,ft4,ft0,ft5
800005d8:	20001553          	fsgnjn.s	fa0,ft0,ft0
800005dc:	00008067          	jalr	zero,0(ra)

800005e0 <cosf>:
800005e0:	700003b7          	lui	t2,0x70000
800005e4:	03838393          	addi	t2,t2,56 # 70000038 <trig_consts>
800005e8:	0003ae07          	flw	ft8,0(t2)
800005ec:	0043ae87          	flw	ft9,4(t2)
800005f0:	0083a387          	flw	ft7,8(t2)
800005f4:	11c57053          	fmul.s	ft0,fa0,ft8
800005f8:	00707053          	fadd.s	ft0,ft0,ft7
800005fc:	c00022d3          	fcvt.w.s	t0,ft0,rdn
80000600:	d002f053          	fcvt.s.w	ft0,t0
80000604:	11d070d3          	fmul.s	ft1,ft0,ft9
80000608:	08157353          	fsub.s	ft6,fa0,ft1
8000060c:	0032f313          	andi	t1,t0,3
80000610:	00100293          	addi	t0,zero,1
80000614:	04530663          	beq	t1,t0,80000660 <cosf_q1>
80000618:	00200293          	addi	t0,zero,2
8000061c:	06530c63          	beq	t1,t0,80000694 <cosf_q2>
80000620:	00300293          	addi	t0,zero,3
80000624:	0a530463          	beq	t1,t0,800006cc <cosf_q3>

80000628 <cosf_cos>:
80000628:	700002b7          	lui	t0,0x70000
8000062c:	05428293          	addi	t0,t0,84 # 70000054 <cos_coeffs>
80000630:	0002a007          	flw	ft0,0(t0)
80000634:	0042a087          	flw	ft1,4(t0)
80000638:	0082a107          	flw	ft2,8(t0)
8000063c:	00c2a187          	flw	ft3,12(t0)
80000640:	0102a287          	flw	ft5,16(t0)
80000644:	10637253          	fmul.s	ft4,ft6,ft6
80000648:	0802704b          	fnmsub.s	ft0,ft4,ft0,ft1
8000064c:	1002704b          	fnmsub.s	ft0,ft4,ft0,ft2
80000650:	1802704b          	fnmsub.s	ft0,ft4,ft0,ft3
80000654:	2802704b          	fnmsub.s	ft0,ft4,ft0,ft5
80000658:	20000553          	fsgnj.s	fa0,ft0,ft0
8000065c:	00008067          	jalr	zero,0(ra)

80000660 <cosf_q1>:
80000660:	700002b7          	lui	t0,0x70000
80000664:	04428293          	addi	t0,t0,68 # 70000044 <sin_coeffs>
80000668:	0002a007          	flw	ft0,0(t0)
8000066c:	0042a087          	flw	ft1,4(t0)
80000670:	0082a107          	flw	ft2,8(t0)
80000674:	00c2a187          	flw	ft3,12(t0)
80000678:	10637253          	fmul.s	ft4,ft6,ft6
8000067c:	0802704b          	fnmsub.s	ft0,ft4,ft0,ft1
80000680:	1002704b          	fnmsub.s	ft0,ft4,ft0,ft2
80000684:	1802704b          	fnmsub.s	ft0,ft4,ft0,ft3
80000688:	10037553          	fmul.s	fa0,ft6,ft0
8000068c:	20a51553          	fsgnjn.s	fa0,fa0,fa0
80000690:	00008067          	jalr	zero,0(ra)

80000694 <cosf_q2>:
80000694:	700002b7          	lui	t0,0x70000
80000698:	05428293          	addi	t0,t0,84 # 70000054 <cos_coeffs>
8000069c:	0002a007          	flw	ft0,0(t0)
800006a0:	0042a087          	flw	ft1,4(t0)
800006a4:	0082a107          	flw	ft2,8(t0)
800006a8:	00c2a187          	flw	ft3,12(t0)
800006ac:	0102a287          	flw	ft5,16(t0)
800006b0:	10637253          	fmul.s	ft4,ft6,ft6
800006b4:	0802704b          	fnmsub.s	ft0,ft4,ft0,ft1
800006b8:	1002704b          	fnmsub.s	ft0,ft4,ft0,ft2
800006bc:	1802704b          	fnmsub.s	ft0,ft4,ft0,ft3
800006c0:	2802704b          	fnmsub.s	ft0,ft4,ft0,ft5
800006c4:	20001553          	fsgnjn.s	fa0,ft0,ft0
800006c8:	00008067          	jalr	zero,0(ra)

800006cc <cosf_q3>:
800006cc:	700002b7          	lui	t0,0x70000
800006d0:	04428293          	addi	t0,t0,68 # 70000044 <sin_coeffs>
800006d4:	0002a007          	flw	ft0,0(t0)
800006d8:	0042a087          	flw	ft1,4(t0)
800006dc:	0082a107          	flw	ft2,8(t0)
800006e0:	00c2a187          	flw	ft3,12(t0)
800006e4:	10637253          	fmul.s	ft4,ft6,ft6
800006e8:	0802704b          	fnmsub.s	ft0,ft4,ft0,ft1
800006ec:	1002704b          	fnmsub.s	ft0,ft4,ft0,ft2
800006f0:	1802704b          	fnmsub.s	ft0,ft4,ft0,ft3
800006f4:	10037553          	fmul.s	fa0,ft6,ft0
800006f8:	00008067          	jalr	zero,0(ra)

800006fc <tanhf>:
800006fc:	ffc10113          	addi	sp,sp,-4
80000700:	00112023          	sw	ra,0(sp)
80000704:	70000537          	lui	a0,0x70000
80000708:	06850513          	addi	a0,a0,104 # 70000068 <tanh_consts>
8000070c:	00052087          	flw	ft1,0(a0)
80000710:	00452107          	flw	ft2,4(a0)
80000714:	00852187          	flw	ft3,8(a0)
80000718:	a0a092d3          	flt.s	t0,ft1,fa0
8000071c:	02029c63          	bne	t0,zero,80000754 <tanh_pos_one>
80000720:	a02512d3          	flt.s	t0,fa0,ft2
80000724:	04029063          	bne	t0,zero,80000764 <tanh_neg_one>
80000728:	10357553          	fmul.s	fa0,fa0,ft3
8000072c:	cedff0ef          	jal	ra,80000418 <expf>
80000730:	70000537          	lui	a0,0x70000
80000734:	06850513          	addi	a0,a0,104 # 70000068 <tanh_consts>
80000738:	00c52207          	flw	ft4,12(a0)
8000073c:	08457053          	fsub.s	ft0,fa0,ft4
80000740:	004570d3          	fadd.s	ft1,fa0,ft4
80000744:	18107553          	fdiv.s	fa0,ft0,ft1
80000748:	00012083          	lw	ra,0(sp)
8000074c:	00410113          	addi	sp,sp,4
80000750:	00008067          	jalr	zero,0(ra)

80000754 <tanh_pos_one>:
80000754:	00c52507          	flw	fa0,12(a0)
80000758:	00012083          	lw	ra,0(sp)
8000075c:	00410113          	addi	sp,sp,4
80000760:	00008067          	jalr	zero,0(ra)

80000764 <tanh_neg_one>:
80000764:	01052507          	flw	fa0,16(a0)
80000768:	00012083          	lw	ra,0(sp)
8000076c:	00410113          	addi	sp,sp,4
80000770:	00008067          	jalr	zero,0(ra)

80000774 <gelu_inplace_vec>:
80000774:	ff010113          	addi	sp,sp,-16
80000778:	00112623          	sw	ra,12(sp)
8000077c:	00812423          	sw	s0,8(sp)
80000780:	00912223          	sw	s1,4(sp)
80000784:	00050413          	addi	s0,a0,0
80000788:	00058493          	addi	s1,a1,0
8000078c:	f0000297          	auipc	t0,0xf0000
80000790:	8f42a187          	flw	ft3,-1804(t0) # 70000080 <gelu_half>
80000794:	f0000297          	auipc	t0,0xf0000
80000798:	8f02a207          	flw	ft4,-1808(t0) # 70000084 <gelu_one>
8000079c:	f0000297          	auipc	t0,0xf0000
800007a0:	8ec2a287          	flw	ft5,-1812(t0) # 70000088 <gelu_coeff>
800007a4:	f0000297          	auipc	t0,0xf0000
800007a8:	8e82a307          	flw	ft6,-1816(t0) # 7000008c <gelu_cubic>
800007ac:	04048063          	beq	s1,zero,800007ec <gelu_inplace_vec+0x78>
800007b0:	00042507          	flw	fa0,0(s0)
800007b4:	10a57053          	fmul.s	ft0,fa0,fa0
800007b8:	10a07053          	fmul.s	ft0,ft0,fa0
800007bc:	10607053          	fmul.s	ft0,ft0,ft6
800007c0:	00057053          	fadd.s	ft0,fa0,ft0
800007c4:	10507553          	fmul.s	fa0,ft0,ft5
800007c8:	f35ff0ef          	jal	ra,800006fc <tanhf>
800007cc:	00a27053          	fadd.s	ft0,ft4,fa0
800007d0:	00042507          	flw	fa0,0(s0)
800007d4:	10057053          	fmul.s	ft0,fa0,ft0
800007d8:	1001f053          	fmul.s	ft0,ft3,ft0
800007dc:	00042027          	fsw	ft0,0(s0)
800007e0:	00440413          	addi	s0,s0,4
800007e4:	fff48493          	addi	s1,s1,-1
800007e8:	fc5ff06f          	jal	zero,800007ac <gelu_inplace_vec+0x38>
800007ec:	00412483          	lw	s1,4(sp)
800007f0:	00812403          	lw	s0,8(sp)
800007f4:	00c12083          	lw	ra,12(sp)
800007f8:	01010113          	addi	sp,sp,16
800007fc:	00008067          	jalr	zero,0(ra)

80000800 <test_gelu_vec>:
80000800:	ff010113          	addi	sp,sp,-16
80000804:	00112623          	sw	ra,12(sp)
80000808:	f0025617          	auipc	a2,0xf0025
8000080c:	8d860613          	addi	a2,a2,-1832 # 700250e0 <gelu_buf>
80000810:	00058293          	addi	t0,a1,0
80000814:	00050313          	addi	t1,a0,0
80000818:	00060393          	addi	t2,a2,0
8000081c:	02028263          	beq	t0,zero,80000840 <test_gelu_vec+0x40>
80000820:	0d02fe57          	vsetvli	t3,t0,e32,m1,ta,ma
80000824:	02036007          	vle32.v	v0,(t1)
80000828:	0203e027          	vse32.v	v0,(t2)
8000082c:	002e1e93          	slli	t4,t3,0x2
80000830:	01d30333          	add	t1,t1,t4
80000834:	01d383b3          	add	t2,t2,t4
80000838:	41c282b3          	sub	t0,t0,t3
8000083c:	fe1ff06f          	jal	zero,8000081c <test_gelu_vec+0x1c>
80000840:	f0025517          	auipc	a0,0xf0025
80000844:	8a050513          	addi	a0,a0,-1888 # 700250e0 <gelu_buf>
80000848:	f2dff0ef          	jal	ra,80000774 <gelu_inplace_vec>
8000084c:	00c12083          	lw	ra,12(sp)
80000850:	01010113          	addi	sp,sp,16
80000854:	00008067          	jalr	zero,0(ra)

80000858 <takelast_vec>:
80000858:	000012b7          	lui	t0,0x1
8000085c:	fff28293          	addi	t0,t0,-1 # fff <OFF_LOG_A_REAL+0xeff>
80000860:	04000313          	addi	t1,zero,64
80000864:	026282b3          	mul	t0,t0,t1
80000868:	00229293          	slli	t0,t0,0x2
8000086c:	00550533          	add	a0,a0,t0
80000870:	04000613          	addi	a2,zero,64
80000874:	00058693          	addi	a3,a1,0
80000878:	02060263          	beq	a2,zero,8000089c <takelast_vec+0x44>
8000087c:	0d0672d7          	vsetvli	t0,a2,e32,m1,ta,ma
80000880:	02056007          	vle32.v	v0,(a0)
80000884:	0206e027          	vse32.v	v0,(a3)
80000888:	00229313          	slli	t1,t0,0x2
8000088c:	00650533          	add	a0,a0,t1
80000890:	006686b3          	add	a3,a3,t1
80000894:	40560633          	sub	a2,a2,t0
80000898:	fe1ff06f          	jal	zero,80000878 <takelast_vec+0x20>
8000089c:	00008067          	jalr	zero,0(ra)

800008a0 <test_takelast_vec>:
800008a0:	ff010113          	addi	sp,sp,-16
800008a4:	00112623          	sw	ra,12(sp)
800008a8:	f0125597          	auipc	a1,0xf0125
800008ac:	83858593          	addi	a1,a1,-1992 # 701250e0 <takelast_buf>
800008b0:	fa9ff0ef          	jal	ra,80000858 <takelast_vec>
800008b4:	00c12083          	lw	ra,12(sp)
800008b8:	01010113          	addi	sp,sp,16
800008bc:	00008067          	jalr	zero,0(ra)

800008c0 <s4d_forward_vec>:
800008c0:	fcc10113          	addi	sp,sp,-52
800008c4:	00112023          	sw	ra,0(sp)
800008c8:	00812223          	sw	s0,4(sp)
800008cc:	00912423          	sw	s1,8(sp)
800008d0:	01212623          	sw	s2,12(sp)
800008d4:	01312823          	sw	s3,16(sp)
800008d8:	01412a23          	sw	s4,20(sp)
800008dc:	01512c23          	sw	s5,24(sp)
800008e0:	01612e23          	sw	s6,28(sp)
800008e4:	03712023          	sw	s7,32(sp)
800008e8:	03812223          	sw	s8,36(sp)
800008ec:	03912423          	sw	s9,40(sp)
800008f0:	03a12623          	sw	s10,44(sp)
800008f4:	03b12823          	sw	s11,48(sp)
800008f8:	fd010113          	addi	sp,sp,-48
800008fc:	00812027          	fsw	fs0,0(sp)
80000900:	00912227          	fsw	fs1,4(sp)
80000904:	01212427          	fsw	fs2,8(sp)
80000908:	01312627          	fsw	fs3,12(sp)
8000090c:	01412827          	fsw	fs4,16(sp)
80000910:	01512a27          	fsw	fs5,20(sp)
80000914:	01612c27          	fsw	fs6,24(sp)
80000918:	01712e27          	fsw	fs7,28(sp)
8000091c:	03812027          	fsw	fs8,32(sp)
80000920:	03912227          	fsw	fs9,36(sp)
80000924:	03a12427          	fsw	fs10,40(sp)
80000928:	03b12627          	fsw	fs11,44(sp)
8000092c:	00050413          	addi	s0,a0,0
80000930:	00058493          	addi	s1,a1,0
80000934:	00060913          	addi	s2,a2,0
80000938:	00068993          	addi	s3,a3,0
8000093c:	70125ab7          	lui	s5,0x70125
80000940:	1e0a8a93          	addi	s5,s5,480 # 701251e0 <s4d_K_buf>
80000944:	700002b7          	lui	t0,0x70000
80000948:	09028293          	addi	t0,t0,144 # 70000090 <s4d_const_two>
8000094c:	0002ad87          	flw	fs11,0(t0)
80000950:	00000a13          	addi	s4,zero,0

80000954 <s4d_chan_loop>:
80000954:	04000293          	addi	t0,zero,64
80000958:	285a5063          	bge	s4,t0,80000bd8 <s4d_done>
8000095c:	002a1293          	slli	t0,s4,0x2
80000960:	005902b3          	add	t0,s2,t0
80000964:	0002a507          	flw	fa0,0(t0)
80000968:	ab1ff0ef          	jal	ra,80000418 <expf>
8000096c:	20a50453          	fsgnj.s	fs0,fa0,fa0
80000970:	00000293          	addi	t0,zero,0

80000974 <s4d_zero_K>:
80000974:	0132dc63          	bge	t0,s3,8000098c <s4d_zero_K_done>
80000978:	00229313          	slli	t1,t0,0x2
8000097c:	006a8333          	add	t1,s5,t1
80000980:	00032023          	sw	zero,0(t1)
80000984:	00128293          	addi	t0,t0,1
80000988:	fedff06f          	jal	zero,80000974 <s4d_zero_K>

8000098c <s4d_zero_K_done>:
8000098c:	00000b13          	addi	s6,zero,0

80000990 <s4d_state_loop>:
80000990:	02000293          	addi	t0,zero,32
80000994:	165b5263          	bge	s6,t0,80000af8 <s4d_state_done>
80000998:	02000293          	addi	t0,zero,32
8000099c:	025a02b3          	mul	t0,s4,t0
800009a0:	016282b3          	add	t0,t0,s6
800009a4:	00229293          	slli	t0,t0,0x2
800009a8:	10000313          	addi	t1,zero,256
800009ac:	00690333          	add	t1,s2,t1
800009b0:	005302b3          	add	t0,t1,t0
800009b4:	0002a507          	flw	fa0,0(t0)
800009b8:	a61ff0ef          	jal	ra,80000418 <expf>
800009bc:	20a51cd3          	fsgnjn.s	fs9,fa0,fa0
800009c0:	02000293          	addi	t0,zero,32
800009c4:	025a02b3          	mul	t0,s4,t0
800009c8:	016282b3          	add	t0,t0,s6
800009cc:	00229293          	slli	t0,t0,0x2
800009d0:	00002337          	lui	t1,0x2
800009d4:	10030313          	addi	t1,t1,256 # 2100 <OFF_A_IMAG>
800009d8:	00690333          	add	t1,s2,t1
800009dc:	005302b3          	add	t0,t1,t0
800009e0:	0002ad07          	flw	fs10,0(t0)
800009e4:	11947553          	fmul.s	fa0,fs0,fs9
800009e8:	a31ff0ef          	jal	ra,80000418 <expf>
800009ec:	20a50c53          	fsgnj.s	fs8,fa0,fa0
800009f0:	11a47553          	fmul.s	fa0,fs0,fs10
800009f4:	bedff0ef          	jal	ra,800005e0 <cosf>
800009f8:	10ac74d3          	fmul.s	fs1,fs8,fa0
800009fc:	11a47553          	fmul.s	fa0,fs0,fs10
80000a00:	ac5ff0ef          	jal	ra,800004c4 <sinf>
80000a04:	10ac7953          	fmul.s	fs2,fs8,fa0
80000a08:	02000293          	addi	t0,zero,32
80000a0c:	00129293          	slli	t0,t0,0x1
80000a10:	025a02b3          	mul	t0,s4,t0
80000a14:	001b1313          	slli	t1,s6,0x1
80000a18:	006282b3          	add	t0,t0,t1
80000a1c:	00229293          	slli	t0,t0,0x2
80000a20:	00004337          	lui	t1,0x4
80000a24:	10030313          	addi	t1,t1,256 # 4100 <OFF_C>
80000a28:	00690333          	add	t1,s2,t1
80000a2c:	005302b3          	add	t0,t1,t0
80000a30:	0002ae07          	flw	ft8,0(t0)
80000a34:	0042ae87          	flw	ft9,4(t0)
80000a38:	700002b7          	lui	t0,0x70000
80000a3c:	09428293          	addi	t0,t0,148 # 70000094 <s4d_const_one>
80000a40:	0002a007          	flw	ft0,0(t0)
80000a44:	0804f0d3          	fsub.s	ft1,fs1,ft0
80000a48:	21290153          	fsgnj.s	ft2,fs2,fs2
80000a4c:	119cf1d3          	fmul.s	ft3,fs9,fs9
80000a50:	11ad7053          	fmul.s	ft0,fs10,fs10
80000a54:	0001f1d3          	fadd.s	ft3,ft3,ft0
80000a58:	1190f253          	fmul.s	ft4,ft1,fs9
80000a5c:	21a17243          	fmadd.s	ft4,ft2,fs10,ft4
80000a60:	18327253          	fdiv.s	ft4,ft4,ft3
80000a64:	119172d3          	fmul.s	ft5,ft2,fs9
80000a68:	11a0f353          	fmul.s	ft6,ft1,fs10
80000a6c:	0862f2d3          	fsub.s	ft5,ft5,ft6
80000a70:	1832f2d3          	fdiv.s	ft5,ft5,ft3
80000a74:	104e7353          	fmul.s	ft6,ft8,ft4
80000a78:	105ef3d3          	fmul.s	ft7,ft9,ft5
80000a7c:	087379d3          	fsub.s	fs3,ft6,ft7
80000a80:	105e7353          	fmul.s	ft6,ft8,ft5
80000a84:	104ef3d3          	fmul.s	ft7,ft9,ft4
80000a88:	00737a53          	fadd.s	fs4,ft6,ft7
80000a8c:	700002b7          	lui	t0,0x70000
80000a90:	09428293          	addi	t0,t0,148 # 70000094 <s4d_const_one>
80000a94:	0002aa87          	flw	fs5,0(t0)
80000a98:	f0000b53          	fmv.w.x	fs6,zero
80000a9c:	00000b93          	addi	s7,zero,0

80000aa0 <s4d_kern_t_loop>:
80000aa0:	053bd863          	bge	s7,s3,80000af0 <s4d_kern_t_done>
80000aa4:	1159f053          	fmul.s	ft0,fs3,fs5
80000aa8:	116a70d3          	fmul.s	ft1,fs4,fs6
80000aac:	08107053          	fsub.s	ft0,ft0,ft1
80000ab0:	100df053          	fmul.s	ft0,fs11,ft0
80000ab4:	002b9293          	slli	t0,s7,0x2
80000ab8:	005a82b3          	add	t0,s5,t0
80000abc:	0002a087          	flw	ft1,0(t0)
80000ac0:	0000f0d3          	fadd.s	ft1,ft1,ft0
80000ac4:	0012a027          	fsw	ft1,0(t0)
80000ac8:	109af153          	fmul.s	ft2,fs5,fs1
80000acc:	112b71d3          	fmul.s	ft3,fs6,fs2
80000ad0:	08317153          	fsub.s	ft2,ft2,ft3
80000ad4:	112af1d3          	fmul.s	ft3,fs5,fs2
80000ad8:	109b7253          	fmul.s	ft4,fs6,fs1
80000adc:	0041f1d3          	fadd.s	ft3,ft3,ft4
80000ae0:	20210ad3          	fsgnj.s	fs5,ft2,ft2
80000ae4:	20318b53          	fsgnj.s	fs6,ft3,ft3
80000ae8:	001b8b93          	addi	s7,s7,1
80000aec:	fb5ff06f          	jal	zero,80000aa0 <s4d_kern_t_loop>

80000af0 <s4d_kern_t_done>:
80000af0:	001b0b13          	addi	s6,s6,1
80000af4:	e9dff06f          	jal	zero,80000990 <s4d_state_loop>

80000af8 <s4d_state_done>:
80000af8:	002a1293          	slli	t0,s4,0x2
80000afc:	00008337          	lui	t1,0x8
80000b00:	10030313          	addi	t1,t1,256 # 8100 <OFF_D>
80000b04:	00690333          	add	t1,s2,t1
80000b08:	005302b3          	add	t0,t1,t0
80000b0c:	0002ab87          	flw	fs7,0(t0)
80000b10:	00000b93          	addi	s7,zero,0

80000b14 <s4d_conv_t_loop>:
80000b14:	0b3bde63          	bge	s7,s3,80000bd0 <s4d_conv_done>
80000b18:	04000293          	addi	t0,zero,64
80000b1c:	025b82b3          	mul	t0,s7,t0
80000b20:	014282b3          	add	t0,t0,s4
80000b24:	00229293          	slli	t0,t0,0x2
80000b28:	005402b3          	add	t0,s0,t0
80000b2c:	0002a007          	flw	ft0,0(t0)
80000b30:	100bff53          	fmul.s	ft10,fs7,ft0
80000b34:	00000c13          	addi	s8,zero,0
80000b38:	0d0072d7          	vsetvli	t0,zero,e32,m1,ta,ma
80000b3c:	f00000d3          	fmv.w.x	ft1,zero
80000b40:	4200d057          	vfmv.s.f	v0,ft1
80000b44:	fff98293          	addi	t0,s3,-1
80000b48:	00229293          	slli	t0,t0,0x2
80000b4c:	005a82b3          	add	t0,s5,t0
80000b50:	04000313          	addi	t1,zero,64
80000b54:	026b83b3          	mul	t2,s7,t1
80000b58:	014383b3          	add	t2,t2,s4
80000b5c:	00239393          	slli	t2,t2,0x2
80000b60:	007403b3          	add	t2,s0,t2
80000b64:	ffc00e13          	addi	t3,zero,-4
80000b68:	f0000e93          	addi	t4,zero,-256
80000b6c:	001b8f13          	addi	t5,s7,1

80000b70 <s4d_conv_j_loop>:
80000b70:	020f0a63          	beq	t5,zero,80000ba4 <s4d_conv_j_done>
80000b74:	0d3f7fd7          	vsetvli	t6,t5,e32,m8,ta,ma
80000b78:	0bc2e407          	vlse32.v	v8,(t0),t3
80000b7c:	0bd3e807          	vlse32.v	v16,(t2),t4
80000b80:	92881c57          	vfmul.vv	v24,v8,v16
80000b84:	07801057          	vfredusum.vs	v0,v24,v0
80000b88:	002f9313          	slli	t1,t6,0x2
80000b8c:	406282b3          	sub	t0,t0,t1
80000b90:	10000313          	addi	t1,zero,256
80000b94:	026f8333          	mul	t1,t6,t1
80000b98:	406383b3          	sub	t2,t2,t1
80000b9c:	41ff0f33          	sub	t5,t5,t6
80000ba0:	fd1ff06f          	jal	zero,80000b70 <s4d_conv_j_loop>

80000ba4 <s4d_conv_j_done>:
80000ba4:	0d007057          	vsetvli	zero,zero,e32,m1,ta,ma
80000ba8:	420010d7          	vfmv.f.s	ft1,v0
80000bac:	001f7f53          	fadd.s	ft10,ft10,ft1
80000bb0:	04000293          	addi	t0,zero,64
80000bb4:	025b82b3          	mul	t0,s7,t0
80000bb8:	014282b3          	add	t0,t0,s4
80000bbc:	00229293          	slli	t0,t0,0x2
80000bc0:	005482b3          	add	t0,s1,t0
80000bc4:	01e2a027          	fsw	ft10,0(t0)
80000bc8:	001b8b93          	addi	s7,s7,1
80000bcc:	f49ff06f          	jal	zero,80000b14 <s4d_conv_t_loop>

80000bd0 <s4d_conv_done>:
80000bd0:	001a0a13          	addi	s4,s4,1
80000bd4:	d81ff06f          	jal	zero,80000954 <s4d_chan_loop>

80000bd8 <s4d_done>:
80000bd8:	00012407          	flw	fs0,0(sp)
80000bdc:	00412487          	flw	fs1,4(sp)
80000be0:	00812907          	flw	fs2,8(sp)
80000be4:	00c12987          	flw	fs3,12(sp)
80000be8:	01012a07          	flw	fs4,16(sp)
80000bec:	01412a87          	flw	fs5,20(sp)
80000bf0:	01812b07          	flw	fs6,24(sp)
80000bf4:	01c12b87          	flw	fs7,28(sp)
80000bf8:	02012c07          	flw	fs8,32(sp)
80000bfc:	02412c87          	flw	fs9,36(sp)
80000c00:	02812d07          	flw	fs10,40(sp)
80000c04:	02c12d87          	flw	fs11,44(sp)
80000c08:	03010113          	addi	sp,sp,48
80000c0c:	00012083          	lw	ra,0(sp)
80000c10:	00412403          	lw	s0,4(sp)
80000c14:	00812483          	lw	s1,8(sp)
80000c18:	00c12903          	lw	s2,12(sp)
80000c1c:	01012983          	lw	s3,16(sp)
80000c20:	01412a03          	lw	s4,20(sp)
80000c24:	01812a83          	lw	s5,24(sp)
80000c28:	01c12b03          	lw	s6,28(sp)
80000c2c:	02012b83          	lw	s7,32(sp)
80000c30:	02412c03          	lw	s8,36(sp)
80000c34:	02812c83          	lw	s9,40(sp)
80000c38:	02c12d03          	lw	s10,44(sp)
80000c3c:	03012d83          	lw	s11,48(sp)
80000c40:	03410113          	addi	sp,sp,52
80000c44:	00008067          	jalr	zero,0(ra)
