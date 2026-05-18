#!/bin/bash
cd "$(dirname "$0")"

# Загрузка .env
set -a; source .env 2>/dev/null; set +a

# Создание директории
mkdir -p ./data/phoenix ./data/logs

# Проверка что Phoenix не запущен
if curl -s http://localhost:${PHOENIX_PORT:-6006} >/dev/null 2>&1; then
    echo "⚠️  Phoenix уже запущен на порту ${PHOENIX_PORT:-6006}"
    exit 1
fi

echo "🔥 Запуск Phoenix..."

# Запуск Phoenix в фоне (без аргументов, всё через ENV)
nohup phoenix serve > ./data/logs/phoenix.log 2>&1 &

PHOENIX_PID=$!
echo $PHOENIX_PID > ./data/phoenix.pid

# Ожидание запуска
for i in {1..30}; do
    if curl -s http://localhost:${PHOENIX_PORT:-6006} >/dev/null 2>&1; then
        echo "✅ Phoenix запущен: http://localhost:${PHOENIX_PORT:-6006}"
        echo "📊 БД: ${PHOENIX_SQL_DATABASE_URL}"
        echo "📋 Лог: ./data/logs/phoenix.log"
        echo "🆔 PID: $PHOENIX_PID"
        exit 0
    fi
    sleep 1
done

echo "❌ Phoenix не запустился за 30 секунд"
echo "Последние 50 строк лога:"
tail -50 ./data/logs/phoenix.log
exit 1
