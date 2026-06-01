
build/exe/hilbert_vec.exe:     file format elf32-littleriscv


Disassembly of section .text:

80000000 <hilbert_scan_vec>:
80000000:	ff010113          	addi	sp,sp,-16
80000004:	00112623          	sw	ra,12(sp)
80000008:	00812423          	sw	s0,8(sp)
8000000c:	00912223          	sw	s1,4(sp)
80000010:	00050413          	addi	s0,a0,0
80000014:	00058493          	addi	s1,a1,0
80000018:	f0000297          	auipc	t0,0xf0000
8000001c:	fe828293          	addi	t0,t0,-24 # 70000000 <hilbert_idx>
80000020:	00001337          	lui	t1,0x1

80000024 <hilbert_loop>:
80000024:	010373d7          	vsetvli	t2,t1,e32,m1,tu,mu
80000028:	0202e007          	vle32.v	v0,(t0)
8000002c:	0e046107          	vloxei32.v	v2,(s0),v0
80000030:	0204e127          	vse32.v	v2,(s1)
80000034:	00239e13          	slli	t3,t2,0x2
80000038:	01c282b3          	add	t0,t0,t3
8000003c:	01c484b3          	add	s1,s1,t3
80000040:	40730333          	sub	t1,t1,t2
80000044:	fe6040e3          	blt	zero,t1,80000024 <hilbert_loop>

80000048 <hilbert_done>:
80000048:	00412483          	lw	s1,4(sp)
8000004c:	00812403          	lw	s0,8(sp)
80000050:	00c12083          	lw	ra,12(sp)
80000054:	01010113          	addi	sp,sp,16
80000058:	00008067          	jalr	zero,0(ra)
