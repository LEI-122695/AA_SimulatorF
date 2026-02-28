from elements.LearningPolicy import LearningPolicy

# Teste com os seus valores exatos
decay_rate = 0.9985
policy = LearningPolicy(epsilon=1.0, decay=decay_rate)

print(f"Início: {policy.epsilon}")

# Simular 500 episódios
for i in range(500):
    policy.decayEpsilon()

expected = 1.0 * (decay_rate ** 500)
print(f"Após 500 episódios:")
print(f"  > Real (Código): {policy.epsilon:.4f}")
print(f"  > Esperado (Math): {expected:.4f}")

if abs(policy.epsilon - expected) < 0.01:
    print("✅ A matemática da classe LearningPolicy está CORRETA.")
else:
    print("❌ ALERTA: A classe LearningPolicy não está a fazer o decay esperado!")