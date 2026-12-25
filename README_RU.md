# Forge AI Prompt — описание на русском

**Forge AI Prompt v0.4.0** — локальный генератор и улучшатель промптов для **Forge Neo**, встроенный в панели **txt2img** и **img2img**.

Возможности: улучшение коротких запросов, описание изображений, поддержка русского и английского ввода, встроенные и пользовательские пресеты, копирование текста, отправка результата в промпт Forge, отображение прогресса в консоли и освобождение видеопамяти перед генерацией текста.

## MOSS Guidance Preview 5 — обновление ветки main

В **Image Generation Enhancement** добавлены экспериментальные режимы APG, Simple SLG, Standard SLG, Prompt Reinjection и Attend-and-Excite для нативной MOSS Image (txt2img без референсов). Старые Soft, Strong, Adaptive и Advanced сохранены; экспериментальный Attention заменён новыми методами.

- Attend-and-Excite автоматически выбирает объекты из обычного текста и JSON Builder, работает со штатным медленным токенизатором Qwen; поле Subject phrases можно оставить пустым.
- Standard SLG и Prompt Reinjection выводят измеренную разницу предсказаний в консоль. Изменение предсказания не гарантирует улучшения картинки.
- APG и Simple SLG требуют эффективный CFG выше 1. Новый Simple SLG не даёт дополнительного эффекта при совпадении с настройками штатного SLG.
- После успешного Send to Prompt интерфейс фокусируется и прокручивается к нужному промпту Forge.

Новые зависимости не требуются. Методы экспериментальные, универсальная совместимость GPU и моделей не подтверждена. [Руководство и ограничения Preview 5](README_MOSS_GUIDANCE_TEST_RU.md).

## Что нового в v0.4.0

- **JSON Builder Plus** для структурированных промптов MOSS: отдельный поиск объектов DINO Base/Tiny или Florence и необязательные локальные фильтры ADetailer.
- Tagger и Qwen независимо описывают выбранную область, все области или сцену. Координаты не меняются при описании.
- Ручное рисование и изменение рамок, список объектов, отмена/повтор, увеличение редактора кнопкой **Expand**.
- Пресеты HD/FHD/2K/4K, портретные и квадратные форматы, смена ориентации, Lock AR, **From Reference** и **From Forge**.
- **Send to Prompt** передаёт JSON вместе с разрешением в соответствующую вкладку Forge без фоновой синхронизации.
- Автоматическая проверка зависимостей детекторов; модели загружаются по мере необходимости. ADetailer использует уже установленные фильтры и ultralytics.

Подробное руководство: [JSON Builder Plus](JSON_BUILDER.md). Если установлен Forge Resolution Advanced Plus, используйте v1.1.1 или новее для совместимости передачи размеров. Экспериментальные патчи Preview 1–16 повторно устанавливать не нужно.

## Что нового в v0.2.19

- Постоянный Worker с однократной инициализацией и кешированием энкодера.
- Dynamic VRAM (AIMDO) на совместимых NVIDIA GPU, с возвратом к обычному загрузчику при недоступности. Видеопамять освобождается после текстового запроса.
- Краткий вывод запуска; предупреждения, ошибки, ход генерации и замеры скорости сохраняются.
- **Insert into Prompt** переносит текст, фокусирует основное поле и плавно прокручивает страницу к нему.
- Загрузка/замена картинки и смена режима не сбрасывают запрос, пресет и параметры. Для совместной обработки изображения и текста включите **Include text instructions with image**.
- **Paste from Clipboard** вставляет картинку из буфера браузера; требуется разрешение на чтение буфера и localhost/HTTPS. Ctrl+V и обычная загрузка также доступны.

## Установка

1. Закройте Forge Neo.
2. Скачайте репозиторий в папку `extensions/forge-ai-prompt` или выполните в папке `extensions`:

   ```bash
   git clone https://github.com/dar06051990-oss/forge-ai-prompt.git
   ```

3. Поместите совместимую генерирующую текст модель `.safetensors` в `models/text_encoder` или `models/text_encoders`. При разработке использовалась `qwen3-vl-4b-heretic.safetensors`. **В архиве расширения самой модели нет.**
4. Запустите Forge Neo обычным способом без `--skip-install`. Установщик автоматически проверит необходимые библиотеки и скачает компоненты ComfyUI в `.runtime`, если они отсутствуют. Отдельный ComfyUI и LM Studio не нужны.
5. Откройте панель **AI Prompt**, выберите модель и **CLIP loader type**, сохраните выбор кнопкой **Save model choice**.
6. Выберите режим **Enhance text** или **Describe image**, укажите запрос и нажмите **Generate Text**.

## Важно

- Расширение не должно переустанавливать PyTorch, CUDA, xFormers, SageAttention или Triton.
- Если удалена **вся папка `venv` самого Forge**, сначала восстановите окружение Forge его штатным запуском. Лишь после этого установщик расширения восстановит свои зависимости.
- Перед генерацией текста расширение выгружает модель изображения из VRAM. При следующей генерации картинки Forge загрузит её снова.
- После обновления до **v0.2.16** русский текст корректно передаётся в worker в кодировке UTF-8. Ранее русские запросы могли искажаться.
- Не удаляйте папки `.runtime` и `user_presets`, а также файлы `.forge_ai_prompt_settings.json` и `json_builder_settings.json` при обновлениях. Если ранее установлены экспериментальные патчи вручную, сохраните резервную копию расширения: локальные правки могут помешать `git pull`. В новой версии все патчи уже включены, повторно применять их не нужно.

Подробное описание, список файлов, устранение ошибок и сведения о стороннем ПО — в [README.md](README.md).

## Лицензия

Forge AI Prompt распространяется на условиях **GNU GPL v3.0**. Полный текст — в [LICENSE](LICENSE).


## Integrated Tagger Prompt (2026-12-17)

See [Tagger documentation](TAGGER_README.md) and [original project](https://github.com/abzaloff/tagger_prompt). Tagger code by abzaloff and modified for this release remains subject to [its non-commercial license](TAGGER_LICENSE.md); the original Forge AI Prompt code retains its own license. Disable the standalone tagger before installing. Move `models/taggers_prompt_models` to `models/ai_prompt`. Missing tagger libraries are installed automatically; existing ONNX Runtime distributions are not replaced.
